"""
Processing Layer — Embedding Generation

Generates 384-dimensional sentence embeddings using either:
1. sentence-transformers (all-MiniLM-L6-v2) when PyTorch is available, or
2. Ollama's local /api/embed endpoint (all-minilm:latest) as a fallback
   when PyTorch DLLs are blocked or EMBEDDING_BACKEND=ollama is set.
"""

import os
import logging
import time

# Force offline mode for air-gapped zero-telemetry local execution
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import requests

from config import (
    EMBEDDING_BACKEND,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    OLLAMA_BASE_URL,
    OLLAMA_EMBED_MODEL,
)

logger = logging.getLogger(__name__)


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D float32 embedding array."""
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return (arr / norm).astype(np.float32) if norm > 0 else arr.astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (arr / norms).astype(np.float32)


class EmbeddingGenerator:
    """
    Generates normalized 384-d sentence embeddings.

    Supports both single-text and batch embedding generation via
    sentence-transformers or Ollama's local embedding API.
    """

    def __init__(self):
        self.dim = EMBEDDING_DIM
        self.backend = None
        self.model = None
        self.model_name = EMBEDDING_MODEL
        self._total_embedded = 0

        load_start = time.time()
        backend_pref = EMBEDDING_BACKEND.lower()

        if backend_pref in ("auto", "sentence_transformers"):
            try:
                logger.info(f"Loading embedding model '{EMBEDDING_MODEL}'...")
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(EMBEDDING_MODEL)
                self.backend = "sentence_transformers"
                self.model_name = EMBEDDING_MODEL
            except (OSError, ImportError) as e:
                if backend_pref == "sentence_transformers":
                    raise
                logger.warning(
                    f"sentence-transformers unavailable ({e}); "
                    f"falling back to Ollama embedding model '{OLLAMA_EMBED_MODEL}'"
                )

        if self.backend is None:
            self._init_ollama_backend()

        load_time = time.time() - load_start
        logger.info(
            f"Embedding model loaded in {load_time:.1f}s "
            f"(backend={self.backend}, model={self.model_name}, dim={self.dim})"
        )

    def _init_ollama_backend(self):
        """Verify Ollama is reachable and warm up the embedding model."""
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": OLLAMA_EMBED_MODEL, "input": ["warmup"]},
            timeout=30,
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings", [])
        if not embeddings or len(embeddings[0]) != self.dim:
            actual_dim = len(embeddings[0]) if embeddings else 0
            raise RuntimeError(
                f"Ollama model '{OLLAMA_EMBED_MODEL}' returned dim={actual_dim}, "
                f"expected {self.dim}"
            )
        self.backend = "ollama"
        self.model_name = OLLAMA_EMBED_MODEL

    def _embed_via_ollama(self, inputs: list[str]) -> np.ndarray:
        """Call Ollama /api/embed and return L2-normalized float32 embeddings."""
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/embed",
            json={"model": self.model_name, "input": inputs},
            timeout=60,
        )
        resp.raise_for_status()
        embeddings = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        return _l2_normalize(embeddings)

    def generate(self, text: str) -> np.ndarray:
        """
        Generate a normalized embedding for a single text string.

        Returns:
            numpy array of shape (384,), dtype float32, L2-normalized
        """
        if self.backend == "ollama":
            embedding = self._embed_via_ollama([text])[0]
        else:
            embedding = self.model.encode(
                text,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype(np.float32)

        self._total_embedded += 1
        return embedding

    def generate_batch(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts at once.

        Returns:
            numpy array of shape (len(texts), 384), dtype float32
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)

        if self.backend == "ollama":
            embeddings = self._embed_via_ollama(texts)
        else:
            embeddings = self.model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=32,
            ).astype(np.float32)

        self._total_embedded += len(texts)
        return embeddings

    @property
    def stats(self) -> dict:
        return {
            "total_embedded": self._total_embedded,
            "backend": self.backend,
            "model": self.model_name,
            "dimension": self.dim,
        }


# ─── Standalone Test ─────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    print("Testing embedding generator...")
    embedder = EmbeddingGenerator()

    text1 = "The quick brown fox jumps over the lazy dog"
    emb1 = embedder.generate(text1)
    print(f"  Single: shape={emb1.shape}, dtype={emb1.dtype}, norm={np.linalg.norm(emb1):.4f}")

    texts = [
        "Machine learning is a subset of artificial intelligence",
        "Python is a popular programming language",
        "The weather today is sunny and warm",
    ]
    emb_batch = embedder.generate_batch(texts)
    print(f"  Batch: shape={emb_batch.shape}, dtype={emb_batch.dtype}")

    sim_12 = np.dot(emb_batch[0], emb_batch[1])
    sim_13 = np.dot(emb_batch[0], emb_batch[2])
    print(f"  Similarity ML↔Python: {sim_12:.4f}")
    print(f"  Similarity ML↔Weather: {sim_13:.4f}")
    print(f"  (ML↔Python should be higher than ML↔Weather)")

    print(f"  Stats: {embedder.stats}")
    print("Embedding test complete!")
