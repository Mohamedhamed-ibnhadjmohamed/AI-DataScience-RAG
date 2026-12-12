"""LLM answer generation service using Ollama.

This module orchestrates the RAG flow and generates grounded answers.
"""

from __future__ import annotations

import os
import re
from typing import Any

import ollama
from dotenv import load_dotenv

from src.context_builder import build_context, build_system_prompt, build_user_prompt
from src.retriever import filter_relevant_chunks, search_similar_chunks


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "qwen3:1.7b"

# Patterns li nkhalliw bihom el réponse tji nadhifa (thinking, tokens spéciaux).
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_TAIL_RE = re.compile(r"<think\b[^>]*>.*\Z", re.IGNORECASE | re.DOTALL)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|<>]*\|>|\[/?INST\]|<<?/?SYS>>", re.IGNORECASE)
_INTERNAL_PREAMBLE_RE = re.compile(
    r"\A\s*(?:thinking process|internal reasoning|chain[- ]of[- ]thought|"
    r"raisonnement interne|réflexion interne|brouillon interne|draft)\s*:.*?"
    r"(?=\n\s*(?:answer|final answer|réponse|réponse finale)\s*:)",
    re.IGNORECASE | re.DOTALL,
)
_ANSWER_LABEL_RE = re.compile(
    r"\A\s*(?:answer|final answer|réponse finale|réponse)\s*:\s*",
    re.IGNORECASE,
)


def clean_model_output(text: str) -> str:
    """Remove model-internal traces from a generated answer.

    Only user-facing content is kept: ``<think`` reasoning blocks, special
    tokens, explicit internal-reasoning preambles, and redundant whitespace are
    stripped. Legitimate Markdown, code blocks and pedagogical explanations are
    preserved.
    """
    if not isinstance(text, str):
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    cleaned = _THINK_OPEN_TAIL_RE.sub("", cleaned)
    cleaned = _THINK_TAG_RE.sub("", cleaned)
    cleaned = _SPECIAL_TOKEN_RE.sub("", cleaned)
    cleaned = _INTERNAL_PREAMBLE_RE.sub("", cleaned)
    cleaned = _ANSWER_LABEL_RE.sub("", cleaned)

    # N7ottou el lignes nadhifin w n9alllou el lignes vides el zaidyn.
    lines = [line.rstrip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _get_config() -> tuple[str, str]:
    """Load Ollama LLM configuration."""
    load_dotenv()
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip() or DEFAULT_OLLAMA_BASE_URL
    model_name = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
    return base_url, model_name


def _get_client() -> ollama.Client:
    """Create an Ollama client using configured base URL."""
    base_url, _ = _get_config()
    return ollama.Client(host=base_url)


def _extract_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract unique source/page references from used chunks."""
    sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for chunk in chunks:
        metadata = chunk.get("metadata") or {}
        source = chunk.get("source", metadata.get("source"))
        page = chunk.get("page", metadata.get("page"))

        source_label = str(source).strip() if source is not None else ""
        page_value: Any = page
        if isinstance(page, str) and page.strip().isdigit():
            page_value = int(page.strip())

        # Ma nraj3ouch source/page ken el metadata ناقصة; ma n inventiwch references.
        if not source_label or page_value is None or page_value == "":
            continue

        key = (source_label, str(page_value))
        if key in seen:
            continue
        seen.add(key)
        sources.append({"source": source_label, "page": page_value})

    return sources


def generate_answer(question: str, context: str) -> str:
    """Generate an answer from a question and retrieved context.

    Args:
        question: User question.
        context: Context built from retrieved chunks.

    Returns:
        Generated answer text.

    Raises:
        ValueError: If question/context is empty.
        RuntimeError: If Ollama call fails or response is empty.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question utilisateur ne doit pas etre vide.")
    if not isinstance(context, str) or not context.strip():
        # Ma ncalliwch LLM bla contexte bech ma ykhdemch 3la fari8.
        raise ValueError("Le contexte ne doit pas etre vide.")

    _, model_name = _get_config()
    client = _get_client()
    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(question, context)

    try:
        response = client.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de la génération de la réponse avec Ollama ({model_name}): {exc}") from exc

    message = getattr(response, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if content is None and isinstance(response, dict):
        content = ((response.get("message") or {}).get("content"))

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("Réponse vide du modèle LLM.")

    cleaned = clean_model_output(content)
    if not cleaned:
        # Ma nraj3ouch réponse vide: n3amlouha kima erreur 3and el service.
        raise RuntimeError("Réponse vide du modèle LLM après nettoyage.")

    return cleaned


def generate_rag_response(question: str) -> dict[str, Any]:
    """Run the full RAG flow and return a structured response.

    Args:
        question: User question.

    Returns:
        Structured response with answer, sources, retrieved chunks, and status.
    """
    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "La question est vide. Merci de saisir une question.",
            "sources": [],
            "retrieved_chunks": [],
            "filtered_chunks": [],
            "has_sufficient_context": False,
            "error": "empty_question",
        }

    try:
        retrieved_chunks = search_similar_chunks(question)
    except Exception as exc:
        return {
            "answer": "Impossible de récupérer les documents pertinents pour le moment.",
            "sources": [],
            "retrieved_chunks": [],
            "filtered_chunks": [],
            "has_sufficient_context": False,
            "error": str(exc),
        }

    relevant_chunks = filter_relevant_chunks(retrieved_chunks)
    if not relevant_chunks:
        return {
            "answer": (
                "Aucun passage pertinent trouvé. "
                "Je ne dispose pas de suffisamment d'informations dans les documents fournis "
                "pour répondre à cette question."
            ),
            "sources": [],
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": [],
            "has_sufficient_context": False,
            "error": None,
        }

    context = build_context(relevant_chunks)
    if not context.strip():
        return {
            "answer": (
                "Aucun passage pertinent trouvé. "
                "Je ne dispose pas de suffisamment d'informations dans les documents fournis "
                "pour répondre à cette question."
            ),
            "sources": [],
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": relevant_chunks,
            "has_sufficient_context": False,
            "error": None,
        }

    try:
        answer = generate_answer(question, context)
    except Exception as exc:
        return {
            "answer": (
                "Une erreur est survenue lors de la génération de la réponse. "
                "Vérifiez que le serveur Ollama est démarré."
            ),
            "sources": _extract_sources(relevant_chunks),
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": relevant_chunks,
            "has_sufficient_context": True,
            "error": str(exc),
        }

    return {
        "answer": answer,
        "sources": _extract_sources(relevant_chunks),
        "retrieved_chunks": retrieved_chunks,
        "filtered_chunks": relevant_chunks,
        "has_sufficient_context": True,
        "error": None,
    }
