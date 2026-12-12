"""Embedding generation service using Ollama.

This module provides helpers to generate text embeddings for the RAG pipeline.
"""

from __future__ import annotations

import os
from typing import Any

import ollama
from dotenv import load_dotenv


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


def _get_config() -> tuple[str, str]:
    """Load Ollama embedding configuration.

    Returns:
        Tuple ``(base_url, model_name)``.
    """
    load_dotenv()
    base_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip() or DEFAULT_OLLAMA_BASE_URL
    model_name = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL
    return base_url, model_name


def _get_client() -> ollama.Client:
    """Create an Ollama client using configured base URL."""
    base_url, _ = _get_config()
    return ollama.Client(host=base_url)


def _validate_text(text: Any) -> str:
    """Validate input text before sending it to Ollama.

    Args:
        text: Candidate text value.

    Returns:
        The validated text as a string.

    Raises:
        ValueError: If text is empty or not a string-like usable value.
    """
    if not isinstance(text, str):
        raise ValueError("Le texte a embedder doit etre une chaine de caracteres.")

    if not text.strip():
        # Ncalliwch Ollama ken el texte feragh; hedha ykassar el qualité w ydi3 temps.
        raise ValueError("Le texte a embedder ne doit pas etre vide.")

    return text


def _extract_embeddings(response: Any) -> list[list[float]]:
    """Extract embeddings from an Ollama response object/dict."""
    embeddings = getattr(response, "embeddings", None)
    if embeddings is None and isinstance(response, dict):
        embeddings = response.get("embeddings")

    if embeddings is None:
        raise RuntimeError("Réponse Ollama invalide: embeddings manquants.")

    return embeddings


def get_embedding(text: str) -> list[float]:
    """Generate an embedding vector for a single text.

    Args:
        text: Input text to embed.

    Returns:
        Embedding vector as a list of floats.

    Raises:
        ValueError: If input text is empty/invalid.
        RuntimeError: If Ollama returns an invalid response.
        Exception: If the Ollama call fails (connection/model/generation error).
    """
    validated_text = _validate_text(text)
    _, model_name = _get_config()
    client = _get_client()

    try:
        response = client.embed(model=model_name, input=validated_text)
        embeddings = _extract_embeddings(response)
        if not embeddings:
            raise RuntimeError("Réponse Ollama invalide: aucun vecteur retourné.")
        return list(embeddings[0])
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Erreur lors de la génération d'embedding avec Ollama ({model_name}): {exc}"
        ) from exc


def get_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of texts.

    Args:
        texts: Input texts to embed.

    Returns:
        List of embedding vectors in the same order as input texts.

    Raises:
        ValueError: If any text is empty/invalid.
        RuntimeError: If Ollama returns an invalid response or mismatched count.
        Exception: If the Ollama call fails.
    """
    if not texts:
        return []

    validated_texts = [_validate_text(text) for text in texts]
    _, model_name = _get_config()
    client = _get_client()

    try:
        # Nba3thou lista f call wa7da bech na7fdhou el ordre w n9alllou les appels.
        response = client.embed(model=model_name, input=validated_texts)
        embeddings = _extract_embeddings(response)

        if len(embeddings) != len(validated_texts):
            raise RuntimeError(
                "Réponse Ollama invalide: nombre de vecteurs différent du nombre de textes."
            )

        return [list(vector) for vector in embeddings]
    except (ValueError, RuntimeError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Erreur lors de la génération des embeddings avec Ollama ({model_name}): {exc}"
        ) from exc


def get_embedding_dimension() -> int:
    """Return the real embedding dimension produced by the configured model.

    Returns:
        Dimension of the embedding vector.
    """
    vector = get_embedding("dimension probe")
    return len(vector)
