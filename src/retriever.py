"""Semantic search and retrieval utilities for the RAG pipeline.

This module retrieves the most relevant chunks from ChromaDB for a user query.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv

from src.embedding_service import get_embedding
from src.vector_store import get_collection, get_collection_count


DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.65


def _get_env_int(name: str, default: int) -> int:
    """Read an integer config value from environment."""
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Configuration invalide pour {name}: '{raw_value}'") from exc


def _get_env_float(name: str, default: float) -> float:
    """Read a float config value from environment."""
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"Configuration invalide pour {name}: '{raw_value}'") from exc


def _get_retrieval_config(top_k: int | None, threshold: float | None) -> tuple[int, float]:
    """Resolve retrieval config from args/env/defaults."""
    load_dotenv()
    resolved_top_k = _get_env_int("TOP_K", DEFAULT_TOP_K) if top_k is None else top_k
    resolved_threshold = (
        _get_env_float("SIMILARITY_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD)
        if threshold is None
        else threshold
    )

    if not isinstance(resolved_top_k, int) or resolved_top_k <= 0:
        raise ValueError("top_k doit etre un entier positif.")
    if not isinstance(resolved_threshold, (int, float)):
        raise ValueError("Le seuil de similarité doit etre numerique.")
    if resolved_threshold < 0 or resolved_threshold > 1:
        raise ValueError("Le seuil de similarité doit etre entre 0 et 1.")

    return resolved_top_k, float(resolved_threshold)


def _distance_to_similarity(distance: float) -> float:
    """Convert Chroma cosine distance to a similarity score.

    Chroma returns cosine *distance* (smaller = more similar). For normalized
    embeddings, cosine distance is typically in [0, 2] and commonly [0, 1].
    We convert with: similarity = 1 - distance.
    """
    # Nconvertiw distance -> similarity bech el seuil (.env) ykoun mafhoum (akber = a7sen).
    return 1.0 - float(distance)


def search_similar_chunks(query: str, top_k: int | None = None, collection=None) -> list[dict[str, Any]]:
    """Search ChromaDB for chunks most similar to a user query.

    Args:
        query: User question.
        top_k: Maximum number of results to return.
        collection: Optional ChromaDB collection (useful for tests).

    Returns:
        List of result dicts containing text, metadata, distance, and similarity.

    Raises:
        ValueError: If query is empty, top_k invalid, or collection is empty.
        RuntimeError: If embedding generation or ChromaDB query fails.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("La question utilisateur ne doit pas etre vide.")

    resolved_top_k, _ = _get_retrieval_config(top_k, None)
    target_collection = collection or get_collection()

    try:
        count = get_collection_count(target_collection)
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de l'accès à la collection ChromaDB: {exc}") from exc

    if count == 0:
        raise ValueError("La collection ChromaDB est vide. Lancez d'abord l'indexation du corpus.")

    try:
        query_embedding = get_embedding(query)
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de la génération de l'embedding de la requête: {exc}") from exc

    try:
        raw = target_collection.query(
            query_embeddings=[query_embedding],
            n_results=min(resolved_top_k, count),
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de la recherche ChromaDB: {exc}") from exc

    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        distance_value = float(distance)
        results.append(
            {
                "text": text or "",
                "metadata": metadata or {},
                "source": (metadata or {}).get("source"),
                "page": (metadata or {}).get("page"),
                "chunk_index": (metadata or {}).get("chunk_index"),
                "distance": distance_value,
                "similarity": _distance_to_similarity(distance_value),
            }
        )

    # Chroma yrajja3 d'habitude trié par distance, ama nconfirmiw el tri bech el comportement yb9a stable.
    results.sort(key=lambda item: item["distance"])
    return results


def filter_relevant_chunks(
    results: list[dict[str, Any]],
    threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Filter retrieved chunks using a similarity threshold.

    Args:
        results: Results returned by ``search_similar_chunks``.
        threshold: Optional similarity threshold override.

    Returns:
        Filtered list of relevant chunks.
    """
    _, resolved_threshold = _get_retrieval_config(None, threshold)
    return [item for item in results if float(item.get("similarity", -1.0)) >= resolved_threshold]


def format_retrieved_chunks(results: list[dict[str, Any]]) -> str:
    """Format retrieval results for readable display.

    Args:
        results: Retrieval results.

    Returns:
        Human-readable string.
    """
    if not results:
        return "Aucun passage pertinent trouvé."

    lines: list[str] = []
    for index, item in enumerate(results, start=1):
        source = item.get("source", "inconnue")
        page = item.get("page", "?")
        distance = item.get("distance")
        similarity = item.get("similarity")
        text = (item.get("text") or "").strip()
        preview = text[:300] + ("..." if len(text) > 300 else "")
        lines.append(
            f"[{index}] source={source} | page={page} | distance={distance:.4f} | similarity={similarity:.4f}\n{preview}"
        )
    return "\n\n".join(lines)
