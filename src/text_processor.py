"""Text cleaning and chunking utilities for the RAG pipeline.

This module prepares extracted PDF pages before embedding/indexing.
"""

from __future__ import annotations

import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120


def _get_env_int(name: str, default: int) -> int:
    """Read an integer setting from environment variables.

    Args:
        name: Environment variable name.
        default: Fallback value used when the variable is missing.

    Returns:
        Parsed integer value.

    Raises:
        ValueError: If the value is present but not a valid integer.
    """
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default

    # Nvalidiw el config men .env bech ma n7abtouch 3la valeur ghalta (ex: "abc").
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"Configuration invalide pour {name}: '{raw_value}'") from exc


def _resolve_chunking_config(chunk_size: int | None, chunk_overlap: int | None) -> tuple[int, int]:
    """Resolve and validate chunking configuration.

    Args:
        chunk_size: Optional chunk size override.
        chunk_overlap: Optional chunk overlap override.

    Returns:
        A validated ``(chunk_size, chunk_overlap)`` tuple.

    Raises:
        ValueError: If values are invalid.
    """
    load_dotenv()

    resolved_size = _get_env_int("CHUNK_SIZE", DEFAULT_CHUNK_SIZE) if chunk_size is None else chunk_size
    resolved_overlap = (
        _get_env_int("CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP) if chunk_overlap is None else chunk_overlap
    )

    if not isinstance(resolved_size, int) or not isinstance(resolved_overlap, int):
        raise ValueError("CHUNK_SIZE et CHUNK_OVERLAP doivent etre des entiers.")

    if resolved_size <= 0:
        raise ValueError("CHUNK_SIZE doit etre un entier positif.")

    if resolved_overlap < 0:
        raise ValueError("CHUNK_OVERLAP doit etre un entier >= 0.")

    # Ken overlap akber wela yssawi size, el splitter ywalli y3awed w ma ykammelch bchwaya.
    if resolved_overlap >= resolved_size:
        raise ValueError("CHUNK_OVERLAP doit etre inferieur a CHUNK_SIZE.")

    return resolved_size, resolved_overlap


def clean_text(text: str) -> str:
    """Clean extracted text while preserving meaningful content.

    Args:
        text: Raw text extracted from a PDF page.

    Returns:
        Cleaned text.
    """
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Nna7iw caractères invisibles (zero-width/control) ama nkhalliou \n w \t bech norganiziw el texte.
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\ufeff]", "", cleaned)

    # Nbadlou tabs b espace w nna7iw espaces zeydin f nafs el line.
    cleaned = cleaned.replace("\t", " ")
    cleaned = re.sub(r"[ ]{2,}", " ", cleaned)

    # Nnadhfou espaces 9bal/ba3d kol line.
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))

    # Nna9sou retours à la ligne zeydin (3+ -> 2) bech structure tba9a mafhouma.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def split_documents(
    pages: list[dict[str, Any]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict[str, Any]]:
    """Split extracted pages into chunks while preserving metadata.

    Args:
        pages: Page records containing at least ``source``, ``page``, and ``text``.
        chunk_size: Optional chunk size override.
        chunk_overlap: Optional chunk overlap override.

    Returns:
        A list of chunk dictionaries with ``source``, ``page``, ``chunk_index``,
        and ``text``.
    """
    if not pages:
        return []

    resolved_size, resolved_overlap = _resolve_chunking_config(chunk_size, chunk_overlap)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page_record in pages:
        source = str(page_record.get("source", "")).strip()
        page_number = page_record.get("page")
        raw_text = page_record.get("text", "")

        if not isinstance(raw_text, str):
            raw_text = str(raw_text)

        text = clean_text(raw_text)
        if not text:
            continue

        # N9assmou kol page wa7adha bech el provenance (source/page) teb9a s7i7a.
        page_chunks = splitter.split_text(text)
        for chunk_text in page_chunks:
            cleaned_chunk = chunk_text.strip()
            if not cleaned_chunk:
                continue

            chunks.append(
                {
                    "source": source,
                    "page": page_number,
                    "chunk_index": chunk_index,
                    "text": cleaned_chunk,
                }
            )
            chunk_index += 1

    return chunks
