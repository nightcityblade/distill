"""Embedding via litellm."""

from typing import Optional

import litellm

DEFAULT_EMBED_MODEL = "ollama/nomic-embed-text"


def embed_texts(texts: list[str], model: Optional[str] = None) -> list[list[float]]:
    """Embed a list of texts and return vectors."""
    model = model or DEFAULT_EMBED_MODEL
    if not texts:
        return []

    # Batch in groups of 32
    all_embeddings = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = litellm.embedding(model=model, input=batch)
        for item in response.data:
            all_embeddings.append(item["embedding"])

    return all_embeddings


def embed_query(text: str, model: Optional[str] = None) -> list[float]:
    """Embed a single query text."""
    result = embed_texts([text], model=model)
    return result[0]
