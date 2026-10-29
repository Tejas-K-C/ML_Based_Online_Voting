"""Thread-safe, TTL-bounded store for mobile-to-laptop fingerprint sessions."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from config import settings


class MobileFingerprintSessions:
    """In-memory session store with automatic expiry of stale entries."""

    def __init__(self, ttl_seconds: int = settings.mobile_session_ttl):
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}

    def _purge(self, now: float) -> None:
        stale = [
            key
            for key, data in self._sessions.items()
            if now - data.get("timestamp", now) > self._ttl
        ]
        for key in stale:
            self._sessions.pop(key, None)

    def put(self, session_id: str, data: Dict[str, Any]) -> None:
        now = time.time()
        payload = dict(data)
        payload["timestamp"] = now
        with self._lock:
            self._purge(now)
            self._sessions[session_id] = payload

    def get(self, session_id: str) -> Optional[Dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._purge(now)
            data = self._sessions.get(session_id)
            return dict(data) if data else None

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


mobile_fp_sessions = MobileFingerprintSessions()
