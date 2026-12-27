"""Unit tests for bounded TTL cache."""

import time

from persian_rag.api.cache import TTLCache


def test_ttl_cache_hit_and_lru_eviction() -> None:
    cache: TTLCache[str] = TTLCache(max_size=2, ttl_seconds=60.0)
    cache.set("a", "1")
    cache.set("b", "2")
    assert cache.get("a") == "1"  # Refreshes "a" as most-recently-used.
    cache.set("c", "3")  # Evicts "b".

    assert cache.get("b") is None
    assert cache.get("a") == "1"
    assert cache.get("c") == "3"
    assert cache.hits == 3
    assert cache.misses == 1


def test_ttl_cache_expires_entries() -> None:
    cache: TTLCache[str] = TTLCache(max_size=4, ttl_seconds=0.03)
    cache.set("k", "val")
    time.sleep(0.05)
    assert cache.get("k") is None
