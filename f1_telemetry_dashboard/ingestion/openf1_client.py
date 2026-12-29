"""
OpenF1 API client with strict in-memory caching and zero disk persistence.
Implements connection pooling, timeout safety, retries, and clean param handling.
"""

import logging
from typing import Any, Dict, List, Optional
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from security.memory_manager import register_cache_clear

logger = logging.getLogger(__name__)


class OpenF1Client:
    """
    High-performance, memory-only client for the OpenF1 REST API.
    Guarantees zero disk writes and provides clean memory purging hooks.
    """

    BASE_URL = "https://api.openf1.org/v1"

    def __init__(self, timeout: float = 15.0, max_retries: int = 3):
        self.timeout = timeout
        self.session = requests.Session()

        # Configure connection pooling and automatic backoff retries for transient errors
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=10, pool_maxsize=20)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        # In-RAM request cache mapping (url, frozenset(params)) -> List[Dict]
        self._ram_cache: Dict[str, Any] = {}
        register_cache_clear(self.clear_cache)

    def clear_cache(self) -> None:
        """Purges all in-memory API response caches."""
        self._ram_cache.clear()

    @staticmethod
    def _build_query_string(params: Dict[str, Any]) -> str:
        """Builds query string preserving OpenF1 comparison operators (>=, <=, >, <)."""
        parts = []
        for k, v in params.items():
            key_str = str(k)
            val_str = quote(str(v), safe=":-.TZ")
            if key_str.endswith((">=", "<=", ">", "<")):
                parts.append(f"{key_str}{val_str}")
            else:
                parts.append(f"{quote(key_str, safe='')}={val_str}")
        return "&".join(parts)

    def get(self, endpoint: str, params: Optional[Dict[str, Any]] = None, use_cache: bool = True) -> List[Dict[str, Any]]:
        """
        Executes a safe GET request to the OpenF1 API.

        - Parses JSON once into memory.
        - Returns empty list if status is non-200 or response is empty.
        - Enforces strictly in-RAM caching if use_cache is True.
        """
        endpoint_clean = endpoint.lstrip("/")
        url = f"{self.BASE_URL}/{endpoint_clean}"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}

        # Build URL and in-RAM cache key without requests double-encoding >= / <= operators
        query_string = self._build_query_string(clean_params)
        request_url = f"{url}?{query_string}" if query_string else url
        cache_query = self._build_query_string(dict(sorted(clean_params.items())))
        cache_key = f"{url}?{cache_query}" if cache_query else url
        if use_cache and cache_key in self._ram_cache:
            return self._ram_cache[cache_key]

        try:
            response = self.session.get(request_url, timeout=self.timeout)
            response.raise_for_status()

            # Parse JSON exactly once to avoid redundant deserialization
            raw_data = response.json()

            if isinstance(raw_data, list):
                result = raw_data
            elif isinstance(raw_data, dict):
                result = [raw_data]
            else:
                result = []

            if use_cache:
                self._ram_cache[cache_key] = result

            return result

        except requests.exceptions.Timeout:
            logger.warning("OpenF1 API timeout after %s seconds for %s", self.timeout, url)
            return []
        except requests.exceptions.RequestException as e:
            logger.warning("OpenF1 API request failed for %s: %s", url, e)
            return []
        except ValueError as e:
            logger.warning("OpenF1 API returned invalid JSON for %s: %s", url, e)
            return []

    def close(self) -> None:
        """Closes the underlying requests session."""
        self.clear_cache()
        self.session.close()
