"""Utilities for loading PDF documents and extracting text for the RAG pipeline.

This module handles PDF validation, page-level text extraction, and corpus loading
from the local ``data/`` directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf


def validate_pdf(file_path: str | Path) -> bool:
    """Validate that a path points to a readable, non-empty PDF file.

    Args:
        file_path: Path to the PDF file.

    Returns:
        ``True`` when the file is a valid PDF that can be opened and contains
        at least one page.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a PDF or cannot be read as a valid PDF.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF introuvable: {path}")

    if not path.is_file():
        raise ValueError(f"Le chemin n'est pas un fichier: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Le fichier n'est pas un PDF: {path}")

    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # pragma: no cover - depends on pymupdf internals
        raise ValueError(f"PDF corrompu ou illisible: {path}") from exc

    try:
        # Nverifiw belli el PDF mouch khawi (ma fih hatta page) bech ma nkamlouch b fichier ma yservi chay.
        if doc.page_count < 1:
            raise ValueError(f"PDF sans pages exploitables: {path}")
    finally:
        doc.close()

    return True


def extract_page_text(page: Any) -> str:
    """Extract and clean text from a single PDF page.

    Args:
        page: A PyMuPDF page object.

    Returns:
        Cleaned page text. Returns an empty string when no text can be extracted.
    """
    text = page.get_text("text") or ""

    # Nnadhfou el texte: na7iw espaces zeydin w lines fergha bech el chunks ykounou aandhom sens.
    lines = [line.strip() for line in text.splitlines()]
    cleaned_lines = [line for line in lines if line]
    return "\n".join(cleaned_lines).strip()


def load_pdf(file_path: str | Path) -> list[dict[str, Any]]:
    """Load a PDF and extract text page by page.

    Args:
        file_path: Path to the PDF file.

    Returns:
        A list of dictionaries with ``source``, ``page`` and ``text`` keys.
        Only pages with extractable text are included.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is not a readable/valid PDF.
    """
    path = Path(file_path)
    validate_pdf(path)

    documents: list[dict[str, Any]] = []

    with pymupdf.open(path) as doc:
        for index in range(doc.page_count):
            page_number = index + 1
            page = doc.load_page(index)
            text = extract_page_text(page)

            if not text:
                print(f"[WARN] Page vide ou sans texte extractible: {path.name} (page {page_number})")
                continue

            documents.append(
                {
                    "source": path.name,
                    "page": page_number,
                    "text": text,
                }
            )

    if not documents:
        raise ValueError(f"Aucun texte extractible dans le PDF: {path.name}")

    return documents


def load_corpus(data_dir: str | Path = "data") -> list[dict[str, Any]]:
    """Load all valid PDF documents from a directory.

    Args:
        data_dir: Directory containing PDF files.

    Returns:
        A list of page-level dictionaries from all successfully loaded PDFs.

    Raises:
        FileNotFoundError: If the directory does not exist.
        ValueError: If no valid PDF documents can be loaded.
    """
    directory = Path(data_dir)

    if not directory.exists():
        raise FileNotFoundError(f"Dossier introuvable: {directory}")

    if not directory.is_dir():
        raise ValueError(f"Le chemin n'est pas un dossier: {directory}")

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"Aucun document PDF valide dans le dossier: {directory}")

    corpus: list[dict[str, Any]] = []
    errors: list[str] = []

    for pdf_path in pdf_files:
        try:
            # Kol PDF yet7all wa7dou; ken wa7ed yfalli ma n7absouch el batch lkol.
            pages = load_pdf(pdf_path)
            corpus.extend(pages)
            print(f"[OK] {pdf_path.name}: {len(pages)} page(s) extractible(s)")
        except Exception as exc:
            message = f"{pdf_path.name}: {exc}"
            errors.append(message)
            print(f"[ERROR] {message}")

    if not corpus:
        details = " | ".join(errors) if errors else "aucun texte extractible"
        raise ValueError(f"Aucun document PDF valide n'a pu etre charge ({details})")

    if errors:
        print(f"[WARN] Chargement termine avec {len(errors)} erreur(s).")

    return corpus
