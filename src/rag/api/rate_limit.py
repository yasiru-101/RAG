"""Thread-safe in-memory sliding-window rate limiter and proxy-aware client IP extractor."""

from collections import deque
import math
import threading
import time
from typing import Callable

from fastapi import Request


class InMemoryRateLimiter:
    """Sliding-window per-IP rate limiter protecting `/api/chat` from abuse."""

    def __init__(
        self,
        *,
        max_requests: int = 15,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize sliding window limits, monotonic clock, and thread lock."""
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.Lock()
        # Store recent request timestamps per client IP in ascending chronological order
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_ip: str) -> tuple[bool, int]:
        """
        Check whether `client_ip` may perform one request now.

        Returns `(allowed, retry_after_seconds)`. When `max_requests <= 0`, limiting is
        disabled and `(True, 0)` is returned immediately.
        """
        if self.max_requests <= 0:
            return True, 0

        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets.get(client_ip)
            if bucket is None:
                bucket = deque()
                self._buckets[client_ip] = bucket

            # Evict timestamps that have fallen outside the active sliding window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                # Compute ceiling seconds until the oldest in-window request expires
                remaining = self.window_seconds - (now - bucket[0])
                retry_after = max(1, math.ceil(remaining))
                return False, retry_after

            bucket.append(now)

            # Periodically prune stale IP keys so long-running containers do not leak memory
            if len(self._buckets) > 1024:
                stale_ips = [
                    ip
                    for ip, ts_queue in self._buckets.items()
                    if not ts_queue or ts_queue[-1] <= cutoff
                ]
                for stale_ip in stale_ips:
                    del self._buckets[stale_ip]

            return True, 0


def extract_client_ip(request: Request) -> str:
    """
    Extract the caller's IP address, respecting `X-Forwarded-For` behind reverse proxies.

    AWS App Runner (Envoy) prepends the original client IP as the leftmost entry of
    `X-Forwarded-For`. Falls back to `request.client.host` for direct local requests.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        # Leftmost entry is the original client IP before proxy hops
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip

    if request.client and request.client.host:
        return request.client.host
    return "unknown"
