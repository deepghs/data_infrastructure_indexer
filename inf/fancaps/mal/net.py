"""Rate limiting, retrying requests and a single-flight cache, shared by every data source."""
import threading
import time
from typing import Callable, Dict

import requests
from ditk import logging

USER_AGENT = 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36'


class RateLimiter:
    """At most ``rate`` calls per second across all threads."""

    def __init__(self, rate: float):
        self._gap = 1.0 / rate
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        with self._lock:
            now = time.time()
            slot = max(now, self._next)
            self._next = slot + self._gap
        if slot > now:
            time.sleep(slot - now)


class Counters:
    """Thread-safe counters for the run summary."""

    def __init__(self):
        self._lock = threading.Lock()
        self._values: Dict[str, int] = {}

    def bump(self, key: str, n: int = 1):
        with self._lock:
            self._values[key] = self._values.get(key, 0) + n

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._values)


COUNTERS = Counters()


def request(method: str, url: str, limiter: RateLimiter, tries: int = 6, timeout: float = 40.0, session=None,
            **kwargs):
    """One HTTP request with retries on 429 and 5xx (honouring ``Retry-After``) and on network errors.

    Raises ``RuntimeError`` once every attempt failed. A 4xx other than 429 is returned to the caller.
    """
    last = None
    for attempt in range(tries):
        limiter.wait()
        try:
            resp = (session or requests).request(method, url, timeout=timeout, **kwargs)
            if resp.status_code in (429, 500, 502, 503, 504):
                last = f'http {resp.status_code}'
                COUNTERS.bump('http_retry')
                retry_after = resp.headers.get('Retry-After')
                time.sleep(min(90, int(retry_after) + 1) if retry_after and retry_after.isdigit()
                           else min(30, 2 ** attempt))
                continue
            return resp
        except requests.RequestException as err:
            last = repr(err)[:200]
            COUNTERS.bump('http_retry')
            time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f'{method} {url} failed: {last}')


class SingleFlightCache:
    """Compute each key once even when several threads ask for it at the same time."""

    def __init__(self):
        self._lock = threading.Lock()
        self._values: Dict[object, object] = {}
        self._key_locks: Dict[object, threading.Lock] = {}

    def get(self, key, compute: Callable[[], object]):
        with self._lock:
            if key in self._values:
                return self._values[key]
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            with self._lock:
                if key in self._values:
                    return self._values[key]
            value = compute()
            with self._lock:
                self._values[key] = value
            return value

    def discard(self, key):
        with self._lock:
            self._values.pop(key, None)


def log_retry(what: str, attempt: int, total: int, err: object, wait: float):
    logging.warning(f'{what} failed ({attempt}/{total}): {err!r}; retry in {wait:.0f}s')
