"""Protection against misuse: rate limit, early upload-size limit, bounded workers.

All state is in memory and per process. With several server instances each one
counts separately, so use the host's firewall as well for a strict limit.
"""
from __future__ import annotations

import asyncio
import ipaddress
import math
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import JSONResponse

FORM_OVERHEAD_BYTES = 64 * 1024  # multipart boundaries and the small text fields


class RateLimiter:
    """At most `limit` requests per client in any `window` seconds. limit <= 0 disables it."""

    def __init__(self, limit: int, window: float = 60.0, max_clients: int = 10_000):
        self.limit, self.window, self.max_clients = limit, window, max_clients
        self._hits: OrderedDict[str, deque] = OrderedDict()
        self._lock = threading.Lock()

    def retry_after(self, client: str, now: float | None = None) -> int:
        """Record a request. Returns 0 if allowed, otherwise the seconds to wait."""
        if self.limit <= 0:
            return 0
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            self._hits.move_to_end(client)
            while hits and hits[0] <= now - self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, math.ceil(hits[0] + self.window - now))
            hits.append(now)
            while len(self._hits) > self.max_clients:  # keep memory bounded
                self._hits.popitem(last=False)
            return 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


class AmbiguousAddress(ValueError):
    """The trusted address header arrived more than once, so one copy may be forged."""


def normalise_ip(text: str) -> str | None:
    """One spelling per visitor, without port or brackets. None if it is not an address."""
    text = text.strip()
    if text.startswith("["):                                  # [2001:db8::1]:443
        host, _, rest = text[1:].partition("]")
        if rest and not (rest[0] == ":" and rest[1:].isdigit()):
            return None
        text = host
    elif text.count(":") == 1:                                # 192.0.2.1:443
        text, _, port = text.partition(":")
        if not port.isdigit():
            return None
    try:
        addr = ipaddress.ip_address(text.partition("%")[0])   # drop an IPv6 zone (%eth0)
    except ValueError:
        return None
    if addr.version == 6 and addr.ipv4_mapped:                # ::ffff:192.0.2.1
        addr = addr.ipv4_mapped
    # One IPv6 user normally controls a whole /64 network.
    return str(ipaddress.ip_network(f"{addr}/64", strict=False)) if addr.version == 6 else str(addr)


def client_key(scope, trusted_header: str = "") -> str:
    """Identify the caller for rate limiting.

    Forwarding headers are written by the caller unless a proxy overwrites them, so
    one is used only if configured. Anything unclear falls back to a shared allowance.
    """
    headers = Headers(scope=scope)
    if trusted_header:
        values = headers.getlist(trusted_header)
        if len(values) > 1:
            raise AmbiguousAddress(trusted_header)
        # The last entry is the one added by the proxy nearest to this server.
        key = normalise_ip(values[0].split(",")[-1]) if values else None
        if key:
            return key
    peer = normalise_ip(str((scope.get("client") or ("",))[0])) or "unknown"
    # Uvicorn replaces the address with X-Forwarded-For for connections from this
    # machine, even when nobody configured that. Do not let it choose the allowance.
    forwarded = ",".join(headers.getlist("x-forwarded-for")).split(",")
    return "forwarded" if peer in {normalise_ip(v) for v in forwarded} else peer


class RequestGuard:
    """ASGI middleware: refuse excess or oversized POSTs before the body is stored."""

    def __init__(self, app, limiter: RateLimiter, max_upload_mb: int, trusted_header: str = ""):
        self.app, self.limiter, self.trusted_header = app, limiter, trusted_header
        self.max_body = max_upload_mb * 1024 * 1024 + FORM_OVERHEAD_BYTES
        self.too_large = f"File is larger than {max_upload_mb} MB."

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)

        try:
            client = client_key(scope, self.trusted_header)
        except AmbiguousAddress:
            return await JSONResponse({"detail": "The request has conflicting address headers."},
                                      400)(scope, receive, send)
        wait = self.limiter.retry_after(client)
        if wait:
            return await JSONResponse(
                {"detail": f"Too many requests. Please wait {wait} seconds and try again."},
                429, {"Retry-After": str(wait)})(scope, receive, send)

        length = Headers(scope=scope).get("content-length", "")
        if length.isdigit() and int(length) > self.max_body:
            return await JSONResponse({"detail": self.too_large}, 413)(scope, receive, send)

        # The declared length may be missing, so count what actually arrives.
        received = 0

        async def counted():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body:
                raise HTTPException(413, self.too_large)
            return message

        await self.app(scope, counted, send)


class JobPool:
    """Runs blocking image work outside the event loop, with a bounded queue."""

    def __init__(self, workers: int, queued: int):
        self.capacity = max(1, workers) + max(0, queued)
        self._pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="image")
        self._lock = threading.Lock()
        self._active = 0

    def _done(self, _future) -> None:
        with self._lock:
            self._active -= 1

    async def run(self, fn, *args):
        with self._lock:
            if self._active >= self.capacity:
                raise HTTPException(503, "The server is busy analysing other images. "
                                         "Please try again in a few seconds.", {"Retry-After": "5"})
            self._active += 1
        try:
            future = self._pool.submit(fn, *args)
        except BaseException:
            self._done(None)
            raise
        future.add_done_callback(self._done)
        return await asyncio.wrap_future(future)
