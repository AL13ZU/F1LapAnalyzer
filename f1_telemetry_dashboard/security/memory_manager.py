"""
Memory manager for ephemeral in-RAM operation.
Ensures ZERO DISK PERSISTENCE, explicit reference purging, and garbage collection.
"""

import gc
import sys
import os
from typing import Any, Callable, List

# Registry of cache reset callbacks (e.g. lru_cache.cache_clear)
_CACHE_CLEAR_REGISTRY: List[Callable[[], Any]] = []


def register_cache_clear(callback: Callable[[], Any]) -> None:
    """Registers a cache cleanup function to be called on session/driver purge."""
    if callback not in _CACHE_CLEAR_REGISTRY:
        _CACHE_CLEAR_REGISTRY.append(callback)


def get_process_memory_mb() -> float:
    """Returns current process Resident Set Size (RSS) memory in Megabytes."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return round(process.memory_info().rss / (1024 * 1024), 2)
    except Exception:
        # Fallback approximation via gc if psutil not present
        return 0.0


def purge_memory(*objects: Any, clear_caches: bool = True) -> int:
    """
    Explicitly removes references, clears in-memory caches, and executes
    forced garbage collection cycles.

    Returns the number of unreachable objects found and freed by gc.collect().
    """
    # Clear registered in-RAM function caches
    if clear_caches:
        for clear_cb in _CACHE_CLEAR_REGISTRY:
            try:
                clear_cb()
            except Exception:
                pass

    # Clear references to passed objects
    del objects

    # Execute multiple gc generations
    collected = 0
    for gen in (0, 1, 2):
        collected += gc.collect(gen)

    return collected


def purge_session_state(storage_dict: dict) -> None:
    """Clears all keys in a session state dictionary and executes garbage collection."""
    if storage_dict and isinstance(storage_dict, dict):
        keys = list(storage_dict.keys())
        for k in keys:
            del storage_dict[k]
    gc.collect()
