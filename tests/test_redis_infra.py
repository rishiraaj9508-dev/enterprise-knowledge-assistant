from redis.exceptions import RedisError

from app.cache.cache_service import CacheService
from app.cache.redis_client import RedisConnection


class InMemoryRedis:
    """Minimal in-memory Redis stand-in for unit tests."""

    def __init__(self, fail: bool = False):
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.fail = fail

    def ping(self) -> bool:
        if self.fail:
            raise RedisError("Connection refused")
        return True

    def get(self, key: str):
        if self.fail:
            raise RedisError("Redis read failed")
        return self.store.get(key)

    def set(self, key: str, value: str):
        if self.fail:
            raise RedisError("Redis write failed")
        self.store[key] = str(value)
        return True

    def setex(self, key: str, ttl: int, value: str):
        if self.fail:
            raise RedisError("Redis setex failed")
        self.store[key] = str(value)
        self.ttls[key] = ttl
        return True

    def incr(self, key: str) -> int:
        if self.fail:
            raise RedisError("Redis incr failed")
        val = int(self.store.get(key, 0)) + 1
        self.store[key] = str(val)
        return val

    def close(self) -> None:
        return None


def test_redis_connection_graceful_degradation():
    conn = RedisConnection(redis_url="redis://localhost:6379/0", enabled=True)
    conn._client = InMemoryRedis(fail=True)
    assert conn.ping() is False

    disabled = RedisConnection(redis_url="redis://localhost:6379/0", enabled=False)
    assert disabled.client is None
    assert disabled.ping() is False


def test_cache_service_json_roundtrip_and_corpus_version():
    conn = RedisConnection(enabled=True)
    conn._client = InMemoryRedis()
    svc = CacheService(connection=conn, enabled=True)

    assert svc.get_corpus_version() == "1"
    assert svc.bump_corpus_version() == "2"

    assert svc.get_json("missing", cache_layer="retrieval") is None
    assert svc.set_json("k1", {"a": 1}, ttl=60, cache_layer="retrieval") is True
    assert svc.get_json("k1", cache_layer="retrieval") == {"a": 1}
    assert conn._client.ttls["k1"] == 60


def test_cache_service_handles_redis_errors_gracefully():
    conn = RedisConnection(enabled=True)
    conn._client = InMemoryRedis(fail=True)
    svc = CacheService(connection=conn, enabled=True)

    assert svc.get_json("k1", cache_layer="embedding") is None
    assert svc.set_json("k1", [1.0, 2.0], ttl=60, cache_layer="embedding") is False
    # Falls back to local corpus version without crashing
    assert svc.bump_corpus_version() == "2"
