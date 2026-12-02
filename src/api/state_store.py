"""Customer rolling feature state & challenge store (Redis with seamless in-memory fallback)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Protocol

from src.features.engineer import CustomerRollingState

logger = logging.getLogger("sentinelpin.state_store")


class StateStore(Protocol):
    backend_name: str

    def get_customer_state(self, customer_id: str) -> CustomerRollingState: ...
    def save_customer_state(self, customer_id: str, state: CustomerRollingState) -> None: ...
    def is_card_frozen(self, customer_id: str) -> bool: ...
    def set_card_frozen(self, customer_id: str, frozen: bool) -> None: ...
    def save_challenge(self, challenge_id: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None: ...
    def pop_challenge(self, challenge_id: str) -> dict[str, Any] | None: ...
    def ping(self) -> dict[str, Any]: ...


class InMemoryStateStore:
    """Thread-safe in-memory state store for local runs, tests, and Redis-free serverless deploys."""

    backend_name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[str, dict[str, Any]] = {}
        self._frozen: set[str] = set()
        self._challenges: dict[str, tuple[float, dict[str, Any]]] = {}

    def get_customer_state(self, customer_id: str) -> CustomerRollingState:
        with self._lock:
            raw = self._states.get(customer_id)
        return CustomerRollingState.from_dict(raw) if raw else CustomerRollingState.empty()

    def save_customer_state(self, customer_id: str, state: CustomerRollingState) -> None:
        with self._lock:
            self._states[customer_id] = state.to_dict()

    def is_card_frozen(self, customer_id: str) -> bool:
        with self._lock:
            return customer_id in self._frozen

    def set_card_frozen(self, customer_id: str, frozen: bool) -> None:
        with self._lock:
            if frozen:
                self._frozen.add(customer_id)
            else:
                self._frozen.discard(customer_id)

    def save_challenge(self, challenge_id: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None:
        with self._lock:
            self._challenges[challenge_id] = (time.time() + ttl_seconds, payload)

    def pop_challenge(self, challenge_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._challenges.pop(challenge_id, None)
        if not item:
            return None
        expires_at, payload = item
        return payload if time.time() <= expires_at else None

    def ping(self) -> dict[str, Any]:
        return {"backend": self.backend_name, "connected": True}


class RedisStateStore:
    """Redis-backed state store for sub-millisecond distributed velocity windows."""

    backend_name = "redis"

    def __init__(self, client: Any, key_prefix: str = "sentinelpin:") -> None:
        self._client = client
        self._prefix = key_prefix

    def _k(self, suffix: str) -> str:
        return f"{self._prefix}{suffix}"

    def get_customer_state(self, customer_id: str) -> CustomerRollingState:
        raw = self._client.get(self._k(f"state:{customer_id}"))
        if not raw:
            return CustomerRollingState.empty()
        return CustomerRollingState.from_dict(json.loads(raw))

    def save_customer_state(self, customer_id: str, state: CustomerRollingState) -> None:
        # Retain rolling customer history for 90 days
        self._client.setex(
            self._k(f"state:{customer_id}"),
            90 * 86400,
            json.dumps(state.to_dict()),
        )

    def is_card_frozen(self, customer_id: str) -> bool:
        return bool(self._client.get(self._k(f"frozen:{customer_id}")))

    def set_card_frozen(self, customer_id: str, frozen: bool) -> None:
        key = self._k(f"frozen:{customer_id}")
        if frozen:
            self._client.set(key, "1")
        else:
            self._client.delete(key)

    def save_challenge(self, challenge_id: str, payload: dict[str, Any], ttl_seconds: int = 300) -> None:
        self._client.setex(self._k(f"challenge:{challenge_id}"), ttl_seconds, json.dumps(payload))

    def pop_challenge(self, challenge_id: str) -> dict[str, Any] | None:
        key = self._k(f"challenge:{challenge_id}")
        pipe = self._client.pipeline()
        pipe.get(key)
        pipe.delete(key)
        raw, _ = pipe.execute()
        return json.loads(raw) if raw else None

    def ping(self) -> dict[str, Any]:
        ok = bool(self._client.ping())
        return {"backend": self.backend_name, "connected": ok}


def create_state_store(redis_url: str | None = None) -> StateStore:
    """Connect to Redis if REDIS_URL is configured and reachable; otherwise fall back to memory."""
    url = redis_url if redis_url is not None else os.getenv("REDIS_URL", "").strip()
    if not url:
        logger.info("REDIS_URL not set; using InMemoryStateStore.")
        return InMemoryStateStore()

    try:
        import redis

        client = redis.Redis.from_url(url, decode_responses=True, socket_connect_timeout=1.5)
        client.ping()
        logger.info("Connected to RedisStateStore at %s", url)
        return RedisStateStore(client)
    except Exception as exc:
        logger.warning("Redis unavailable (%s); falling back to InMemoryStateStore.", exc)
        return InMemoryStateStore()
