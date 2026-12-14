"""Small dependency-free inference metrics used by health and observability."""
from __future__ import annotations

from threading import Lock

_lock = Lock()
_requests = 0
_errors = 0
_total_latency_ms = 0.0


def record_request(latency_ms: float, error: bool = False) -> None:
    global _requests, _errors, _total_latency_ms
    with _lock:
        _requests += 1
        _errors += int(error)
        _total_latency_ms += latency_ms


def snapshot() -> dict:
    with _lock:
        return {
            "requests": _requests,
            "errors": _errors,
            "average_latency_ms": round(_total_latency_ms / _requests, 3) if _requests else 0.0,
        }
