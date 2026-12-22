from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from redis.exceptions import RedisError

from app.cache.redis_client import RedisConnection, redis_connection
from app.config import settings

logger = logging.getLogger(__name__)


def _record_cache_metric(cache_layer: str, outcome: str, duration_seconds: float) -> None:
    """Record cache observability metrics if Prometheus metrics are registered."""
    try:
        from app.observability import metrics

        metrics.record_cache_operation(cache_layer=cache_layer, outcome=outcome, duration=duration_seconds)
    except Exception:
        # Metrics module may not be initialized in early phases or isolated unit tests
        pass


class CacheService:
    """Dedicated Redis caching layer for embeddings, retrieval, and answers."""

    CORPUS_VERSION_KEY = "eka:meta:corpus_version"

    def __init__(
        self,
        connection: RedisConnection | None = None,
        enabled: bool | None = None,
    ):
        self.connection = connection or redis_connection
        self._enabled_override = enabled
        self._local_corpus_version: int = 1

    @property
    def enabled(self) -> bool:
        if self._enabled_override is not None:
            return self._enabled_override
        return bool(settings.cache_enabled and self.connection.enabled)

    @staticmethod
    def hash_payload(payload: Any) -> str:
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @staticmethod
    def normalize_text(text: str) -> str:
        return " ".join(text.strip().lower().split())

    def get_corpus_version(self) -> str:
        if not self.enabled:
            return str(self._local_corpus_version)
        client = self.connection.client
        if client is None:
            return str(self._local_corpus_version)
        try:
            val = client.get(self.CORPUS_VERSION_KEY)
            if val is None:
                client.set(self.CORPUS_VERSION_KEY, str(self._local_corpus_version))
                return str(self._local_corpus_version)
            return str(val)
        except RedisError as exc:
            logger.warning("Redis get_corpus_version failed: %s", exc)
            return str(self._local_corpus_version)

    def bump_corpus_version(self) -> str:
        self._local_corpus_version += 1
        if not self.enabled:
            return str(self._local_corpus_version)
        client = self.connection.client
        if client is None:
            return str(self._local_corpus_version)
        try:
            new_val = client.incr(self.CORPUS_VERSION_KEY)
            self._local_corpus_version = int(new_val)
            logger.info("Corpus cache version bumped to %s", new_val)
            return str(new_val)
        except RedisError as exc:
            logger.warning("Redis bump_corpus_version failed: %s", exc)
            return str(self._local_corpus_version)

    def get_json(self, key: str, *, cache_layer: str = "generic") -> Any | None:
        start = time.perf_counter()
        if not self.enabled:
            _record_cache_metric(cache_layer, "bypass", time.perf_counter() - start)
            return None

        client = self.connection.client
        if client is None:
            _record_cache_metric(cache_layer, "bypass", time.perf_counter() - start)
            return None

        try:
            raw = client.get(key)
            duration = time.perf_counter() - start
            if raw is None:
                _record_cache_metric(cache_layer, "miss", duration)
                return None
            data = json.loads(raw)
            _record_cache_metric(cache_layer, "hit", duration)
            return data
        except (RedisError, json.JSONDecodeError, TypeError) as exc:
            duration = time.perf_counter() - start
            _record_cache_metric(cache_layer, "error", duration)
            logger.warning("Redis cache get failed for %s (%s): %s", cache_layer, key, exc)
            return None

    def set_json(self, key: str, value: Any, ttl: int, *, cache_layer: str = "generic") -> bool:
        if not self.enabled or ttl <= 0:
            return False

        client = self.connection.client
        if client is None:
            return False

        start = time.perf_counter()
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            client.setex(key, ttl, serialized)
            return True
        except (RedisError, TypeError, ValueError) as exc:
            _record_cache_metric(cache_layer, "error", time.perf_counter() - start)
            logger.warning("Redis cache set failed for %s (%s): %s", cache_layer, key, exc)
            return False


cache_service = CacheService()
