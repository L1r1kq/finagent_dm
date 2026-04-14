"""Langfuse integration for LLM tracing and observability.

Provides decorators and context managers to trace agent calls,
LLM invocations, and tool executions.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable
from contextlib import contextmanager

import structlog
from langfuse import Langfuse

from src.config import settings

logger = structlog.get_logger(__name__)

_langfuse: Langfuse | None = None


def get_langfuse() -> Langfuse | None:
    """Lazily initialize and return the global Langfuse client."""
    global _langfuse
    if _langfuse is not None:
        return _langfuse

    try:
        _langfuse = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_HOST,
        )
        logger.info("langfuse.initialized", host=settings.LANGFUSE_HOST)
        return _langfuse
    except Exception as e:
        logger.warning("langfuse.init_failed", error=str(e))
        return None


def trace_agent(agent_name: str):
    """Decorator to trace an agent node execution in Langfuse."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            lf = get_langfuse()
            start = time.time()

            trace = None
            if lf:
                try:
                    trace = lf.trace(
                        name=f"agent.{agent_name}",
                        metadata={"agent": agent_name},
                    )
                except Exception:
                    pass

            try:
                result = func(*args, **kwargs)
                latency_ms = (time.time() - start) * 1000

                if trace:
                    try:
                        trace.update(
                            output=str(result)[:2000] if result else None,
                            metadata={
                                "agent": agent_name,
                                "latency_ms": round(latency_ms, 1),
                                "status": "success",
                            },
                        )
                    except Exception:
                        pass

                logger.info(
                    "trace.agent.success",
                    agent=agent_name,
                    latency_ms=round(latency_ms, 1),
                )
                return result

            except Exception as e:
                latency_ms = (time.time() - start) * 1000
                if trace:
                    try:
                        trace.update(
                            metadata={
                                "agent": agent_name,
                                "latency_ms": round(latency_ms, 1),
                                "status": "error",
                                "error": str(e),
                            },
                        )
                    except Exception:
                        pass
                logger.error("trace.agent.error", agent=agent_name, error=str(e))
                raise

        return wrapper
    return decorator


@contextmanager
def trace_llm_call(model: str, agent_name: str, prompt_name: str = ""):
    """Context manager to trace an individual LLM call."""
    lf = get_langfuse()
    start = time.time()
    generation = None

    if lf:
        try:
            trace = lf.trace(name=f"llm.{agent_name}.{prompt_name}")
            generation = trace.generation(
                name=prompt_name or "llm_call",
                model=model,
                metadata={"agent": agent_name},
            )
        except Exception:
            pass

    try:
        yield generation
        latency_ms = (time.time() - start) * 1000

        if generation:
            try:
                generation.end(metadata={"latency_ms": round(latency_ms, 1), "status": "success"})
            except Exception:
                pass

    except Exception as e:
        latency_ms = (time.time() - start) * 1000
        if generation:
            try:
                generation.end(
                    metadata={"latency_ms": round(latency_ms, 1), "status": "error", "error": str(e)},
                    level="ERROR",
                )
            except Exception:
                pass
        raise


def flush() -> None:
    """Flush pending Langfuse events."""
    lf = get_langfuse()
    if lf:
        try:
            lf.flush()
        except Exception:
            pass
