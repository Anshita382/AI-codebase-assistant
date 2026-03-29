import json
import hashlib
from typing import Optional
import redis
from app.config import get_settings


class CacheService:
    """Redis cache with graceful fallback to in-memory dict."""

    def __init__(self):
        self.settings = get_settings()
        self._redis = None
        self._fallback: dict[str, str] = {}
        self._connected = False
        self._connect()

    def _connect(self):
        try:
            self._redis = redis.from_url(
                self.settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
            )
            self._redis.ping()
            self._connected = True
        except Exception:
            self._connected = False
            self._redis = None

    def _make_key(self, prefix: str, text: str) -> str:
        h = hashlib.md5(text.encode()).hexdigest()
        return f"cba:{prefix}:{h}"

    def get(self, prefix: str, key: str) -> Optional[str]:
        cache_key = self._make_key(prefix, key)
        try:
            if self._connected and self._redis:
                return self._redis.get(cache_key)
        except Exception:
            pass
        return self._fallback.get(cache_key)

    def set(self, prefix: str, key: str, value: str, ttl: int = 3600):
        cache_key = self._make_key(prefix, key)
        try:
            if self._connected and self._redis:
                self._redis.setex(cache_key, ttl, value)
                return
        except Exception:
            pass
        self._fallback[cache_key] = value

    def get_json(self, prefix: str, key: str) -> Optional[dict]:
        raw = self.get(prefix, key)
        if raw:
            return json.loads(raw)
        return None

    def set_json(self, prefix: str, key: str, value: dict, ttl: int = 3600):
        self.set(prefix, key, json.dumps(value), ttl)

    def invalidate(self, prefix: str, key: str):
        cache_key = self._make_key(prefix, key)
        try:
            if self._connected and self._redis:
                self._redis.delete(cache_key)
        except Exception:
            pass
        self._fallback.pop(cache_key, None)

    @property
    def is_connected(self) -> bool:
        return self._connected


# Singleton
_cache = None


def get_cache() -> CacheService:
    global _cache
    if _cache is None:
        _cache = CacheService()
    return _cache
