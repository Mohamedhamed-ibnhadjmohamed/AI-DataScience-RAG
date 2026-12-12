"""Evaluation utilities for the RAG pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.llm_service import generate_rag_response
from src.retriever import filter_relevant_chunks, search_similar_chunks


def _normalize_source(source: str | None) -> str:
    """Normalize source names for comparison (case-insensitive, basename-like)."""
    if source is None:
        return ""
    value = str(source).strip().replace("\\", "/")
    return value.split("/")[-1].lower()


def _source_key(item: dict[str, Any]) -> tuple[str, str]:
    """Build a comparable (source, page) key."""
    source = _normalize_source(item.get("source"))
    page = item.get("page")
    page_str = "" if page is None else str(page).strip()
    return (source, page_str)


def _unique_keys(items: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return unique source/page keys while preserving order."""
    seen: set[tuple[str, str]] = set()
    result: list[tuple[str, str]] = []
    for item in items:
        key = _source_key(item)
        if not key[0] or not key[1]:
            continue
        if key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def evaluate_retrieval(question: str, expected_sources: list[dict[str, Any]], k: int = 4, collection=None) -> dict[str, Any]:
    """Evaluate retrieval quality for one question.

    Metrics are computed only when expected sources are provided.
    """
    result: dict[str, Any] = {
        "question": question,
        "k": k,
        "retrieved_sources": [],
        "expected_sources": expected_sources,
        "hit_rate_at_k": None,
        "recall_at_k": None,
        "mrr": None,
        "error": None,
    }
    if not expected_sources:
        return result

    try:
        retrieved = search_similar_chunks(question, top_k=k, collection=collection)
    except Exception as exc:
        result["error"] = str(exc)
        return result

    retrieved_keys = _unique_keys(retrieved)
    expected_keys = _unique_keys(expected_sources)
    result["retrieved_sources"] = [{"source": s, "page": p} for s, p in retrieved_keys]

    if not expected_keys:
        return result

    # Hit Rate@K: au moins une source attendue trouvee dans les top-k.
    hits = [key for key in expected_keys if key in retrieved_keys]
    result["hit_rate_at_k"] = 1.0 if hits else 0.0

    # Recall@K: proportion des sources attendues retrouvees.
    result["recall_at_k"] = len(hits) / len(expected_keys)

    # MRR: rang du premier resultat pertinent (1-based).
    rank = None
    for idx, key in enumerate(retrieved_keys, start=1):
        if key in expected_keys:
            rank = idx
            break
    result["mrr"] = (1.0 / rank) if rank else 0.0
    return result


def evaluate_answer(question: str, expected_answer: str | None, generated_answer: str | None) -> dict[str, Any]:
    """Evaluate generated answer with automatic heuristic + manual rubric placeholders.

    Automatic lexical overlap is a weak proxy, not a semantic quality score.
    """
    result: dict[str, Any] = {
        "question": question,
        "automatic": {
            "exact_match": None,
            "token_overlap_f1": None,
            "note": "Heuristic lexical metrics only; human review required for semantic quality.",
        },
        "manual_rubric": {
            "accuracy": None,
            "relevance": None,
            "clarity": None,
            "context_faithfulness": None,
            "citation_quality": None,
            "scale": "1-5 (human-rated)",
        },
    }
    if not expected_answer or not generated_answer:
        return result

    expected = str(expected_answer).strip().lower()
    generated = str(generated_answer).strip().lower()
    result["automatic"]["exact_match"] = expected == generated

    # Token overlap F1 (heuristique simple) - ma nconsideriwchha semantic metric.
    exp_tokens = [t for t in ''.join(c if c.isalnum() else ' ' for c in expected).split() if t]
    gen_tokens = [t for t in ''.join(c if c.isalnum() else ' ' for c in generated).split() if t]
    if not exp_tokens or not gen_tokens:
        result["automatic"]["token_overlap_f1"] = 0.0
        return result

    exp_set = set(exp_tokens)
    gen_set = set(gen_tokens)
    common = exp_set & gen_set
    precision = len(common) / len(gen_set)
    recall = len(common) / len(exp_set)
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall / (precision + recall))
    result["automatic"]["token_overlap_f1"] = round(f1, 4)
    return result


def evaluate_citations(generated_sources: list[dict[str, Any]] | None, expected_sources: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Evaluate citation presence/consistency against expected sources.

    Citation accuracy here means: proportion of generated citations that match expected sources.
    """
    generated = generated_sources or []
    expected = expected_sources or []
    gen_keys = _unique_keys(generated)
    exp_keys = _unique_keys(expected)

    result = {
        "generated_sources": [{"source": s, "page": p} for s, p in gen_keys],
        "expected_sources": [{"source": s, "page": p} for s, p in exp_keys],
        "citation_accuracy": None,
        "has_citation": len(gen_keys) > 0,
        "missing_expected_sources": [{"source": s, "page": p} for s, p in exp_keys if s and p and (s, p) not in gen_keys],
        "unexpected_sources": [{"source": s, "page": p} for s, p in gen_keys if s and p and (s, p) not in exp_keys],
    }

    if not gen_keys:
        result["citation_accuracy"] = 1.0 if not exp_keys else 0.0
        return result

    matched = [key for key in gen_keys if key in exp_keys]
    result["citation_accuracy"] = len(matched) / len(gen_keys)
    return result


def evaluate_abstention(answer: str | None, answerable: bool) -> dict[str, Any]:
    """Evaluate whether the system abstains when question is not answerable."""
    text = (answer or "").lower()
    abstention_markers = [
        "ne contient pas",
        "insuffisant",
        "pas suffisamment",
        "pas de suffisamment",
        "je ne dispose pas",
        "je ne dispose pas de suffisamment d'informations",
        "cannot answer",
        "not enough information",
        "not found in the provided documents",
        "je n'ai pas trouvé",
        "je ne peux pas",
    ]
    abstained = any(marker in text for marker in abstention_markers)
    passed = abstained if not answerable else not abstained
    return {
        "answerable": answerable,
        "abstained": abstained,
        "abstention_correct": passed,
    }


def run_evaluation(dataset: list[dict[str, Any]], k: int = 4, collection=None, include_generation: bool = True) -> dict[str, Any]:
    """Run evaluation over a dataset and return structured results."""
    rows: list[dict[str, Any]] = []
    for item in dataset:
        question = str(item.get("question", "")).strip()
        expected_answer = item.get("expected_answer")
        expected_sources = item.get("expected_sources") or []
        answerable = bool(item.get("answerable", True))

        retrieval = evaluate_retrieval(question, expected_sources, k=k, collection=collection) if answerable else {
            "question": question, "k": k, "retrieved_sources": [], "expected_sources": expected_sources,
            "hit_rate_at_k": None, "recall_at_k": None, "mrr": None, "error": None,
        }

        generated_answer = None
        generated_sources: list[dict[str, Any]] = []
        generation_error = None
        has_sufficient_context = None
        if include_generation:
            try:
                rag_result = generate_rag_response(question)
                generated_answer = rag_result.get("answer")
                generated_sources = rag_result.get("sources") or []
                generation_error = rag_result.get("error")
                has_sufficient_context = rag_result.get("has_sufficient_context")
            except Exception as exc:
                generation_error = str(exc)

        answer_eval = evaluate_answer(question, expected_answer, generated_answer)
        citation_eval = evaluate_citations(generated_sources, expected_sources)
        abstention_eval = evaluate_abstention(generated_answer, answerable)

        rows.append({
            "question": question,
            "category": item.get("category"),
            "answerable": answerable,
            "expected_answer": expected_answer,
            "expected_sources": expected_sources,
            "generated_answer": generated_answer,
            "generated_sources": generated_sources,
            "has_sufficient_context": has_sufficient_context,
            "retrieval": retrieval,
            "answer_eval": answer_eval,
            "citation_eval": citation_eval,
            "abstention_eval": abstention_eval,
            "error": generation_error or retrieval.get("error"),
        })

    # Aggregate automatic metrics (only where defined).
    def _avg(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    hit_rates = [r["retrieval"]["hit_rate_at_k"] for r in rows if r["retrieval"]["hit_rate_at_k"] is not None]
    recalls = [r["retrieval"]["recall_at_k"] for r in rows if r["retrieval"]["recall_at_k"] is not None]
    mrrs = [r["retrieval"]["mrr"] for r in rows if r["retrieval"]["mrr"] is not None]
    citation_accs = [r["citation_eval"]["citation_accuracy"] for r in rows if r["citation_eval"]["citation_accuracy"] is not None]
    abstention_accs = [1.0 if r["abstention_eval"]["abstention_correct"] else 0.0 for r in rows if r["generated_answer"] is not None]

    summary = {
        "total_questions": len(rows),
        "answerable_questions": sum(1 for r in rows if r["answerable"]),
        "unanswerable_questions": sum(1 for r in rows if not r["answerable"]),
        "automatic_metrics": {
            "hit_rate_at_k": _avg(hit_rates),
            "recall_at_k": _avg(recalls),
            "mrr": _avg(mrrs),
            "citation_accuracy": _avg(citation_accs),
            "abstention_accuracy": _avg(abstention_accs),
        },
        "notes": [
            "Answer quality metrics (accuracy/relevance/clarity/faithfulness/citation quality) require human evaluation.",
            "Token overlap F1 is a lexical heuristic only, not a semantic score.",
        ],
    }
    return {"summary": summary, "results": rows}


def save_evaluation_report(report: dict[str, Any], output_dir: str | Path = "evaluation/results") -> dict[str, str]:
    """Save evaluation report as JSON and CSV summaries."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "evaluation_report.json"
    csv_path = out / "evaluation_report.csv"
    summary_path = out / "summary.json"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(report.get("summary", {}), ensure_ascii=False, indent=2), encoding="utf-8")

    # CSV (simple flat columns)
    import csv
    fieldnames = [
        "question", "category", "answerable", "generated_answer", "expected_sources", "generated_sources",
        "hit_rate_at_k", "recall_at_k", "mrr", "citation_accuracy", "abstention_correct", "error"
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in report.get("results", []):
            writer.writerow({
                "question": row.get("question"),
                "category": row.get("category"),
                "answerable": row.get("answerable"),
                "generated_answer": row.get("generated_answer"),
                "expected_sources": json.dumps(row.get("expected_sources"), ensure_ascii=False),
                "generated_sources": json.dumps(row.get("generated_sources"), ensure_ascii=False),
                "hit_rate_at_k": row.get("retrieval", {}).get("hit_rate_at_k"),
                "recall_at_k": row.get("retrieval", {}).get("recall_at_k"),
                "mrr": row.get("retrieval", {}).get("mrr"),
                "citation_accuracy": row.get("citation_eval", {}).get("citation_accuracy"),
                "abstention_correct": row.get("abstention_eval", {}).get("abstention_correct"),
                "error": row.get("error"),
            })

    return {"json": str(json_path), "csv": str(csv_path), "summary": str(summary_path)}
