"""Build or refresh the ChromaDB index from PDFs in data/."""

from __future__ import annotations

import json
from pathlib import Path

from src.document_loader import load_pdf
from src.text_processor import split_documents
from src.vector_store import add_documents, get_collection, get_collection_count


def _load_manifest_documents(data_dir: str = "data", manifest_path: str = "data/corpus_manifest.json") -> list[dict]:
    """Load corpus documents from manifest when available, else all PDFs in data/."""
    manifest = Path(manifest_path)
    base = Path(data_dir)
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        docs: list[dict] = []
        for item in payload.get("documents", []):
            filename = item.get("filename")
            if not filename:
                continue
            pdf_path = Path(filename)
            if not pdf_path.is_absolute():
                # Manifest stores paths like "data/file.pdf"; normalize for Windows/Linux.
                pdf_path = Path.cwd() / pdf_path
            if pdf_path.exists():
                docs.extend(load_pdf(pdf_path))
        if docs:
            return docs, str(manifest).replace("\\", "/")
    # Fallback: load every PDF in data/ (useful for quick local tests).
    from src.document_loader import load_corpus

    return load_corpus(str(base)), str(base)


def main() -> None:
    """Index the local PDF corpus into ChromaDB."""
    documents, source_label = _load_manifest_documents("data")
    chunks = split_documents(documents)
    collection = get_collection()
    added = add_documents(chunks, collection=collection)
    total = get_collection_count(collection)

    # Résumé par document (nombre de pages chargées = enregistrements page).
    pages_by_source: dict[str, int] = {}
    for doc in documents:
        source = str(doc.get("source", "unknown"))
        pages_by_source[source] = pages_by_source.get(source, 0) + 1

    print(f"Documents chargés depuis {source_label} : {len(pages_by_source)} PDF")
    name_width = max((len(name) for name in pages_by_source), default=0)
    for source, page_count in pages_by_source.items():
        print(f"{source.ljust(name_width)} : {page_count} pages")
    print(f"Total : {len(documents)} enregistrements page -> {total} chunks indexés")


if __name__ == "__main__":
    main()
