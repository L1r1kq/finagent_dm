from __future__ import annotations

import json
import redis
from datetime import datetime
from typing import Any

from src.config import settings


class RedisSessionMemory:
    """Short-term session memory backed by Redis.

    Stores the current conversation context, intermediate agent results,
    and user preferences with automatic TTL expiration.
    """

    def __init__(self, session_id: str = "default") -> None:
        self._redis = redis.from_url(
            settings.REDIS_URL,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        self._session_id = session_id
        self._ttl = settings.REDIS_SESSION_TTL
        self._available: bool = self.ping()

    def _key(self, suffix: str) -> str:
        return f"finagent:{self._session_id}:{suffix}"

    def set_context(self, key: str, value: Any) -> None:
        """Store a value in session context with TTL."""
        if not self._available:
            return
        serialized = json.dumps(value, default=str, ensure_ascii=False)
        self._redis.setex(self._key(key), self._ttl, serialized)

    def get_context(self, key: str) -> Any | None:
        """Retrieve a value from session context."""
        if not self._available:
            return None
        raw = self._redis.get(self._key(key))
        if raw is None:
            return None
        return json.loads(raw)

    def append_message(self, role: str, content: str) -> None:
        """Append a chat message to the conversation history."""
        if not self._available:
            return
        message = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self._redis.rpush(self._key("messages"), json.dumps(message, ensure_ascii=False))
        self._redis.expire(self._key("messages"), self._ttl)

    def get_messages(self, limit: int = 50) -> list[dict]:
        """Retrieve recent conversation messages."""
        if not self._available:
            return []
        raw_messages = self._redis.lrange(self._key("messages"), -limit, -1)
        return [json.loads(m) for m in raw_messages]

    def store_agent_result(self, agent_name: str, result: dict) -> None:
        """Cache an intermediate agent result for the current session."""
        self.set_context(f"agent_result:{agent_name}", {
            "result": result,
            "timestamp": datetime.now().isoformat(),
        })

    def get_agent_result(self, agent_name: str) -> dict | None:
        """Retrieve cached agent result."""
        data = self.get_context(f"agent_result:{agent_name}")
        if data:
            return data.get("result")
        return None

    def set_user_preference(self, key: str, value: Any) -> None:
        """Store a user preference (risk profile, language, etc.)."""
        prefs = self.get_context("user_preferences") or {}
        prefs[key] = value
        self.set_context("user_preferences", prefs)

    def get_user_preferences(self) -> dict:
        """Retrieve all user preferences."""
        return self.get_context("user_preferences") or {}

    def clear_session(self) -> None:
        """Delete all data for the current session."""
        if not self._available:
            return
        pattern = self._key("*")
        keys = self._redis.keys(pattern)
        if keys:
            self._redis.delete(*keys)

    def ping(self) -> bool:
        """Check Redis connectivity."""
        try:
            return self._redis.ping()
        except Exception:
            return False


def get_session_memory(session_id: str = "default") -> RedisSessionMemory:
    """Factory for session memory instances."""
    return RedisSessionMemory(session_id)
