"""Streamlit UI for the AI & Data Science RAG assistant."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ollama
import streamlit as st
from dotenv import load_dotenv

from src import llm_service
from src import vector_store


def _load_config() -> dict[str, str]:
    """Load UI-related config from environment (without exposing secrets)."""
    load_dotenv()
    return {
        "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
        or "http://localhost:11434",
        "llm_model": os.getenv("LLM_MODEL", "qwen3:1.7b").strip() or "qwen3:1.7b",
        "embedding_model": os.getenv("EMBEDDING_MODEL", "nomic-embed-text").strip()
        or "nomic-embed-text",
    }


@st.cache_data(ttl=30, show_spinner=False)
def _check_ollama_status(base_url: str) -> tuple[bool, str]:
    """Check Ollama connectivity. Cached briefly to avoid repeated calls."""
    try:
        # Ntestiw connection b list() simple; ken tfailet nraj3ou message nafhem.
        client = ollama.Client(host=base_url)
        client.list()
        return True, "Connecté"
    except Exception:
        return False, "Indisponible"


@st.cache_data(ttl=15, show_spinner=False)
def _get_indexed_chunks_count() -> tuple[int | None, str | None]:
    """Return indexed chunk count from ChromaDB."""
    try:
        count = vector_store.get_collection_count(vector_store.get_collection())
        return count, None
    except Exception as exc:
        return None, str(exc)


def _init_session_state() -> None:
    """Initialize chat history in session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _clear_history() -> None:
    """Clear only chat history (not the vector DB)."""
    st.session_state.messages = []


def _format_source_label(source: dict[str, Any]) -> str:
    """Format one source entry for display."""
    raw_name = source.get("source")
    name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() else "source inconnue"
    page = source.get("page")
    page_text = str(page).strip() if page is not None and str(page).strip() else "inconnue"
    return f"{name} — page {page_text}"


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render sources used for an assistant answer."""
    with st.expander("Sources consultées", expanded=False):
        if not sources:
            st.caption("Aucune source disponible pour cette réponse.")
            return

        for source in sources:
            label = _format_source_label(source)
            source_name = str(source.get("source", "")).strip()
            source_path = Path("data") / source_name if source_name else None

            if source_path and source_path.exists():
                st.markdown(f"- `{label}`  \n  Référence locale : `{source_path.as_posix()}`")
            else:
                st.markdown(f"- `{label}`")


def _chunk_debug_key(chunk: dict[str, Any]) -> tuple[Any, ...]:
    """Build a stable key to compare retrieved vs filtered chunks."""
    metadata = chunk.get("metadata") or {}
    return (
        chunk.get("source", metadata.get("source")),
        chunk.get("page", metadata.get("page")),
        chunk.get("chunk_index", metadata.get("chunk_index")),
        str(chunk.get("text", "")),
        round(float(chunk.get("distance", -1.0)), 8),
    )


def _render_diagnostic_panel(message: dict[str, Any]) -> None:
    """Render retrieval diagnostics for one assistant message."""
    retrieved_chunks = message.get("retrieved_chunks") or []
    filtered_chunks = message.get("filtered_chunks") or []
    error = message.get("error")

    with st.expander("Mode diagnostic : passages récupérés", expanded=False):
        if error and not retrieved_chunks:
            st.info("Aucun passage à afficher pour le diagnostic (erreur avant ou pendant la récupération).")
            return

        if not retrieved_chunks:
            st.info("Aucun passage pertinent trouvé pour cette question.")
            return

        kept_keys = {_chunk_debug_key(chunk) for chunk in filtered_chunks}
        st.caption(
            f"{len(retrieved_chunks)} passage(s) récupéré(s) · {len(filtered_chunks)} retenu(s) après le seuil de pertinence."
        )

        for index, chunk in enumerate(retrieved_chunks, start=1):
            metadata = chunk.get("metadata") or {}
            source = chunk.get("source", metadata.get("source"))
            page = chunk.get("page", metadata.get("page"))
            chunk_index = chunk.get("chunk_index", metadata.get("chunk_index"))
            distance = chunk.get("distance")
            similarity = chunk.get("similarity")
            text = str(chunk.get("text", "")).strip() or "(Contenu vide)"
            is_kept = _chunk_debug_key(chunk) in kept_keys

            status = "Retenu" if is_kept else "Rejeté (sous seuil)"
            st.markdown(f"**Résultat {index} — {status}**")
            cols = st.columns(4)
            cols[0].markdown(f"**Source**\n\n{source if source not in (None, '') else 'inconnue'}")
            cols[1].markdown(f"**Page**\n\n{page if page not in (None, '') else 'inconnue'}")
            cols[2].markdown(f"**Index du passage**\n\n{chunk_index if chunk_index is not None else 'inconnu'}")
            if isinstance(distance, (int, float)) and isinstance(similarity, (int, float)):
                cols[3].markdown(f"**Distance / Similarité**\n\n{float(distance):.4f} / {float(similarity):.4f}")
            else:
                cols[3].markdown("**Distance / Similarité**\n\nN/A")
            st.caption("Distance cosinus (plus petit = plus proche) · Similarité = 1 - distance")
            st.code(text)
            st.divider()


def _render_message(message: dict[str, Any], diagnostic_mode: bool = False) -> None:
    """Render one chat message from history."""
    role = message.get("role", "assistant")
    content = message.get("content", "")
    with st.chat_message(role):
        st.markdown(content)

        if role == "assistant":
            sources = message.get("sources") or []
            error = message.get("error")
            has_context = message.get("has_sufficient_context")
            if has_context is False and not error:
                st.caption("Réponse basée sur un contexte insuffisant ou absent.")
            if error:
                st.warning("Une erreur technique a été détectée pendant le traitement.")
            if sources or has_context is not None or error:
                _render_sources(sources)
            if diagnostic_mode:
                _render_diagnostic_panel(message)


def _handle_user_question(question: str, diagnostic_mode: bool = False) -> None:
    """Run RAG pipeline for a question and store messages in history."""
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents…"):
            # Ncalliw el pipeline RAG existant; app.py ma y3awdch yimplementi logique retrieval/LLM.
            result = llm_service.generate_rag_response(question)

        answer = result.get("answer", "Aucune réponse générée.")
        sources = result.get("sources") or []
        error = result.get("error")
        has_sufficient_context = bool(result.get("has_sufficient_context"))
        retrieved_chunks = result.get("retrieved_chunks") or []
        filtered_chunks = result.get("filtered_chunks") or []

        st.markdown(answer)
        if not has_sufficient_context and not error:
            st.caption("Réponse basée sur un contexte insuffisant ou absent.")
        if error:
            st.warning("Le système a rencontré un problème technique. Vérifiez que le serveur Ollama est démarré et que la base est indexée.")
            st.caption(f"Détail : {error}")
        _render_sources(sources)

        message_payload = {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "error": error,
            "has_sufficient_context": has_sufficient_context,
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": filtered_chunks,
        }
        if diagnostic_mode:
            _render_diagnostic_panel(message_payload)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "error": error,
            "has_sufficient_context": has_sufficient_context,
            "retrieved_chunks": retrieved_chunks,
            "filtered_chunks": filtered_chunks,
        }
    )


def main() -> None:
    """Render the Streamlit RAG application."""
    st.set_page_config(
        page_title="Assistant IA & Data Science",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    config = _load_config()
    _init_session_state()

    st.title("Assistant IA & Data Science")
    st.caption("Votre assistant d'apprentissage local basé sur l'IA")
    st.markdown(
        "Posez vos questions sur l'**IA**, le **Machine Learning**, le **Deep Learning**, le **NLP** "
        "ou la **Data Science**. L'assistant répond à partir des documents PDF indexés localement (RAG)."
    )

    with st.sidebar:
        st.header("À propos")
        st.write(
            "Assistant local basé sur une architecture RAG : recherche sémantique dans vos documents, "
            "puis génération de réponse avec Ollama."
        )

        st.subheader("Configuration")
        st.markdown(f"- **LLM:** `{config['llm_model']}`")
        st.markdown(f"- **Embeddings:** `{config['embedding_model']}`")

        ollama_ok, ollama_label = _check_ollama_status(config["ollama_base_url"])
        if ollama_ok:
            st.success(f"Ollama : {ollama_label}")
        else:
            st.error(f"Ollama : {ollama_label}")
            st.caption("Vérifiez que le serveur Ollama est démarré et que les modèles sont installés.")

        st.subheader("Base de connaissances")
        chunks_count, chunks_error = _get_indexed_chunks_count()
        if chunks_error:
            st.warning("Impossible de lire la base vectorielle.")
            st.caption(f"Détail : {chunks_error}")
        else:
            st.metric("Passages indexés", chunks_count or 0)
            if (chunks_count or 0) == 0:
                st.caption("Aucun passage indexé. Lancez l'indexation du corpus avant de poser des questions.")

        st.subheader("Diagnostic")
        diagnostic_mode = st.toggle("Mode diagnostic", value=False, help="Afficher les passages récupérés, les scores et le filtrage.")
        st.caption("Affiche les détails de récupération pour chaque question.")

        st.divider()
        st.button("Réinitialiser la conversation", on_click=_clear_history, use_container_width=True)
        st.caption("La conversation est réinitialisée uniquement pour cette session (la base vectorielle reste intacte).")

    for message in st.session_state.messages:
        _render_message(message, diagnostic_mode=diagnostic_mode)

    if not st.session_state.messages:
        st.info("Exemple : *Qu'est-ce que le Machine Learning ?* / *Explique le NLP simplement.*")

    prompt = st.chat_input("Posez votre question…")
    if prompt:
        question = prompt.strip()
        if not question:
            st.warning("Veuillez saisir une question non vide.")
        else:
            _handle_user_question(question, diagnostic_mode=diagnostic_mode)


if __name__ == "__main__":
    main()
