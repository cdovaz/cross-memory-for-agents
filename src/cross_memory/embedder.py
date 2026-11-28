"""Fast local ONNX embedder."""

from functools import lru_cache
from typing import Sequence

from fastembed import TextEmbedding

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_embedder(model_name: str = DEFAULT_MODEL) -> TextEmbedding:
    """Lazy-load and cache the local ONNX embedding model."""
    return TextEmbedding(model_name=model_name)


def embed_text(text: str, model_name: str = DEFAULT_MODEL) -> list[float]:
    """Generate a single embedding vector for text."""
    embedder = get_embedder(model_name)
    vec = next(embedder.embed([text]))
    return vec.tolist()


def embed_batch(texts: Sequence[str], model_name: str = DEFAULT_MODEL) -> list[list[float]]:
    """Generate embedding vectors for a batch of texts."""
    embedder = get_embedder(model_name)
    return [v.tolist() for v in embedder.embed(list(texts))]
