from __future__ import annotations

from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer

from app.cache.cache_service import CacheService, cache_service as default_cache_service
from app.config import settings


class EmbeddingService:
    """Wrapper around SentenceTransformer for normalized dense embeddings with Redis caching."""

    def __init__(
        self,
        model_name: str | None = None,
        cache_service: CacheService | None = None,
    ):
        self.model_name = model_name or settings.embedding_model
        self.cache_service = cache_service or default_cache_service
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                self._model = SentenceTransformer(self.model_name)
        return self._model

    def _cache_key(self, text: str) -> str:
        digest = self.cache_service.hash_payload({"model": self.model_name, "text": text})
        return f"eka:emb:{self.model_name}:{digest}"

    def _get_cached_vector(self, text: str) -> np.ndarray | None:
        key = self._cache_key(text)
        cached = self.cache_service.get_json(key, cache_layer="embedding")
        if not isinstance(cached, dict):
            return None
        if cached.get("model") != self.model_name:
            return None
        vec = cached.get("vector")
        if not isinstance(vec, list) or not vec:
            return None
        return np.asarray(vec, dtype=np.float32)

    def _set_cached_vector(self, text: str, vector: np.ndarray) -> None:
        key = self._cache_key(text)
        payload = {"model": self.model_name, "vector": vector.tolist()}
        self.cache_service.set_json(
            key,
            payload,
            ttl=settings.embedding_cache_ttl,
            cache_layer="embedding",
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        results: list[np.ndarray | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_texts: list[str] = []

        for idx, text in enumerate(texts):
            cached = self._get_cached_vector(text)
            if cached is not None:
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(text)

        if missing_texts:
            computed = self.model.encode(
                missing_texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            computed_arr = np.asarray(computed, dtype=np.float32)
            for pos, orig_idx in enumerate(missing_indices):
                vec = computed_arr[pos]
                results[orig_idx] = vec
                self._set_cached_vector(missing_texts[pos], vec)

        return np.vstack(results)  # type: ignore[arg-type]

    def embed_query(self, query: str) -> np.ndarray:
        cached = self._get_cached_vector(query)
        if cached is not None:
            return cached.reshape(1, -1)

        embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        arr = np.asarray(embedding, dtype=np.float32)
        self._set_cached_vector(query, arr[0])
        return arr


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
