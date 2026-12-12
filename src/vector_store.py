"""ChromaDB vector storage for the RAG pipeline.

This module stores chunk embeddings and metadata in a persistent ChromaDB collection.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv

from src.embedding_service import get_embeddings


DEFAULT_CHROMA_PERSIST_DIRECTORY = "database"
DEFAULT_CHROMA_COLLECTION_NAME = "ai_datascience_documents"


def _get_config() -> tuple[str, str]:
    """Load ChromaDB configuration from environment.

    Returns:
        Tuple ``(persist_directory, collection_name)``.
    """
    load_dotenv()
    persist_directory = (
        os.getenv("CHROMA_PERSIST_DIRECTORY", DEFAULT_CHROMA_PERSIST_DIRECTORY).strip()
        or DEFAULT_CHROMA_PERSIST_DIRECTORY
    )
    collection_name = (
        os.getenv("CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_COLLECTION_NAME).strip()
        or DEFAULT_CHROMA_COLLECTION_NAME
    )
    return persist_directory, collection_name


def get_chroma_client(persist_directory: str | None = None) -> chromadb.PersistentClient:
    """Create or return a persistent ChromaDB client.

    Args:
        persist_directory: Optional override for the persistence directory.

    Returns:
        A configured ``chromadb.PersistentClient``.
    """
    configured_dir, _ = _get_config()
    target_dir = Path(persist_directory or configured_dir)
    # Nkhalliw el dossier yetsna3 wa7dou ken ma mch mawjoud bech el indexing mayfallitch.
    target_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(target_dir))


def get_collection(
    client: chromadb.PersistentClient | None = None,
    collection_name: str | None = None,
):
    """Create or retrieve the ChromaDB collection.

    Args:
        client: Optional existing ChromaDB client.
        collection_name: Optional collection name override.

    Returns:
        A ChromaDB collection configured for cosine similarity.
    """
    _, configured_name = _get_config()
    chroma_client = client or get_chroma_client()
    name = collection_name or configured_name
    return chroma_client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def _sanitize_id_part(value: Any) -> str:
    """Sanitize a value for use in a stable chunk ID."""
    text = str(value).strip()
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"[^A-Za-z0-9._:-]", "_", text)
    return text or "unknown"


def build_chunk_id(chunk: dict[str, Any]) -> str:
    """Build a stable unique ID for a chunk.

    Args:
        chunk: Chunk dictionary containing metadata.

    Returns:
        Stable chunk identifier.
    """
    source = _sanitize_id_part(chunk.get("source", "unknown"))
    page = _sanitize_id_part(chunk.get("page", "0"))
    chunk_index = _sanitize_id_part(chunk.get("chunk_index", "0"))
    return f"{source}::page_{page}::chunk_{chunk_index}"


def _validate_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a chunk before insertion.

    Args:
        chunk: Raw chunk dictionary.

    Returns:
        Normalized chunk dictionary.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    required_fields = ("source", "page", "chunk_index", "text")
    for field in required_fields:
        if field not in chunk:
            raise ValueError(f"Chunk invalide: champ manquant '{field}'.")

    source = str(chunk["source"]).strip()
    text = str(chunk["text"]).strip()
    page = chunk["page"]
    chunk_index = chunk["chunk_index"]

    if not source:
        raise ValueError("Chunk invalide: source vide.")
    if not text:
        raise ValueError("Chunk invalide: texte vide.")
    if not isinstance(page, int) or page < 1:
        raise ValueError("Chunk invalide: page doit etre un entier >= 1.")
    if not isinstance(chunk_index, int) or chunk_index < 0:
        raise ValueError("Chunk invalide: chunk_index doit etre un entier >= 0.")

    return {
        "source": source,
        "page": page,
        "chunk_index": chunk_index,
        "text": text,
    }


def add_documents(
    chunks: list[dict[str, Any]],
    collection=None,
) -> int:
    """Add chunk documents to ChromaDB.

    Args:
        chunks: Chunk records produced by ``text_processor.split_documents``.
        collection: Optional ChromaDB collection.

    Returns:
        Number of chunks added/upserted.

    Raises:
        ValueError: If chunk data is invalid.
        RuntimeError: If embedding generation or ChromaDB insertion fails.
    """
    if not chunks:
        return 0

    target_collection = collection or get_collection()
    validated_chunks = [_validate_chunk(chunk) for chunk in chunks]

    ids = [build_chunk_id(chunk) for chunk in validated_chunks]
    documents = [chunk["text"] for chunk in validated_chunks]
    metadatas = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in validated_chunks
    ]
    source_names = sorted({chunk["source"] for chunk in validated_chunks})

    try:
        embeddings = get_embeddings(documents)
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de la génération des embeddings pour l'indexation: {exc}") from exc

    if len(embeddings) != len(validated_chunks):
        raise RuntimeError("Nombre d'embeddings incohérent avec le nombre de chunks.")

    try:
        # N7otou el chunks jdod (upsert) bech ma yetsajjlouch doublons ki na3mlou reindex.
        target_collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Ken document tbaddel w walla a9sar, nafs7ou el chunks l9dom elli ma 3adhomch mawjoudeen.
        new_ids_by_source: dict[str, set[str]] = {}
        for chunk, chunk_id in zip(validated_chunks, ids):
            new_ids_by_source.setdefault(chunk["source"], set()).add(chunk_id)

        for source_name in source_names:
            existing = target_collection.get(where={"source": source_name}, include=[])
            existing_ids = existing.get("ids", []) if isinstance(existing, dict) else []
            stale_ids = [item_id for item_id in existing_ids if item_id not in new_ids_by_source.get(source_name, set())]
            if stale_ids:
                target_collection.delete(ids=stale_ids)
    except Exception as exc:
        raise RuntimeError(f"Erreur lors de l'insertion dans ChromaDB: {exc}") from exc

    return len(validated_chunks)


def get_collection_count(collection=None) -> int:
    """Return the number of stored chunks in the collection.

    Args:
        collection: Optional ChromaDB collection.

    Returns:
        Number of stored items.
    """
    target_collection = collection or get_collection()
    return int(target_collection.count())


def clear_collection(collection=None) -> None:
    """Clear all data from the configured collection.

    Args:
        collection: Optional ChromaDB collection.
    """
    target_collection = collection or get_collection()
    # Nfasskhou el contenu mta3 el collection ama ma nams7ouch el projet wala el PDFs.
    existing = target_collection.get()
    ids = existing.get("ids", []) if isinstance(existing, dict) else []
    if ids:
        target_collection.delete(ids=ids)
