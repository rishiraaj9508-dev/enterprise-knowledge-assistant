from __future__ import annotations

import logging
from typing import Optional

from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry

from app.config import settings

logger = logging.getLogger(__name__)


class RedisConnection:
    """Manages the application's Redis connection with graceful fallback."""

    def __init__(
        self,
        redis_url: str | None = None,
        enabled: bool | None = None,
        decode_responses: bool = True,
    ):
        self.redis_url = redis_url if redis_url is not None else settings.redis_url
        self.enabled = settings.cache_enabled if enabled is None else enabled
        self.decode_responses = decode_responses
        self._client: Optional[Redis] = None

    @property
    def client(self) -> Optional[Redis]:
        if not self.enabled or not self.redis_url:
            return None
        if self._client is None:
            try:
                self._client = Redis.from_url(
                    self.redis_url,
                    decode_responses=self.decode_responses,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                    retry=Retry(NoBackoff(), 0),
                    health_check_interval=30,
                )
            except Exception as exc:
                logger.warning("Failed to initialize Redis client: %s", exc)
                self._client = None
        return self._client

    def ping(self) -> bool:
        client = self.client
        if client is None:
            return False
        try:
            return bool(client.ping())
        except RedisError as exc:
            logger.warning("Redis ping failed: %s", exc)
            return False

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception as exc:
                logger.warning("Error closing Redis client: %s", exc)
            finally:
                self._client = None


redis_connection = RedisConnection()
