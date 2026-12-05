"""Streamlit entry point for the AI & Data Science RAG assistant.

This file will host the user interface. The RAG pipeline will be added in later
sprints.
"""

import streamlit as st


def main() -> None:
    """Render the initial application placeholder."""
    st.set_page_config(page_title="AI & Data Science Assistant", page_icon="📚")
    st.title("AI & Data Science Assistant")
    st.write(
        "Documentary assistant based on Retrieval-Augmented Generation (RAG). "
        "The application is under development."
    )
    st.info("Sprint 0: project structure initialized. Features will be added next.")


if __name__ == "__main__":
    main()
