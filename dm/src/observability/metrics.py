"""Prometheus metrics for FinAgent system monitoring.

Exposes metrics on a /metrics endpoint (port 8000) for Prometheus scraping.
"""

from __future__ import annotations

import threading
from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    Info,
    start_http_server,
    REGISTRY,
)

import structlog

logger = structlog.get_logger(__name__)

ANALYSIS_REQUESTS = Counter(
    "finagent_analysis_requests_total",
    "Total analysis requests",
    ["ticker", "status"],
)

ANALYSIS_LATENCY = Histogram(
    "finagent_analysis_latency_seconds",
    "Analysis pipeline latency in seconds",
    ["ticker"],
    buckets=[5, 10, 15, 20, 30, 45, 60, 90, 120],
)

AGENT_LATENCY = Histogram(
    "finagent_agent_latency_seconds",
    "Individual agent latency in seconds",
    ["agent_name"],
    buckets=[1, 2, 5, 10, 15, 20, 30, 60],
)

LLM_CALLS = Counter(
    "finagent_llm_calls_total",
    "Total LLM API calls",
    ["model", "agent_name", "status"],
)

LLM_TOKENS = Counter(
    "finagent_llm_tokens_total",
    "Total LLM tokens consumed",
    ["model", "direction"],
)

ACTIVE_SESSIONS = Gauge(
    "finagent_active_sessions",
    "Number of active user sessions",
)

MEMORY_OPERATIONS = Counter(
    "finagent_memory_operations_total",
    "Memory store operations",
    ["store", "operation", "status"],
)

ERRORS = Counter(
    "finagent_errors_total",
    "Total errors",
    ["component", "error_type"],
)

SYSTEM_INFO = Info(
    "finagent",
    "FinAgent system information",
)


_metrics_started = False
_lock = threading.Lock()


def start_metrics_server(port: int = 8000) -> None:
    """Start the Prometheus metrics HTTP server in a daemon thread."""
    global _metrics_started
    with _lock:
        if _metrics_started:
            return
        try:
            start_http_server(port)
            _metrics_started = True
            SYSTEM_INFO.info({
                "version": "1.0.0",
                "llm_model": "llama3.1:8b",
                "framework": "langgraph",
            })
            logger.info("metrics.server_started", port=port)
        except Exception as e:
            logger.warning("metrics.server_failed", port=port, error=str(e))


def record_analysis_request(ticker: str, status: str = "success") -> None:
    ANALYSIS_REQUESTS.labels(ticker=ticker, status=status).inc()


def record_analysis_latency(ticker: str, seconds: float) -> None:
    ANALYSIS_LATENCY.labels(ticker=ticker).observe(seconds)


def record_agent_latency(agent_name: str, seconds: float) -> None:
    AGENT_LATENCY.labels(agent_name=agent_name).observe(seconds)


def record_llm_call(model: str, agent_name: str, status: str = "success") -> None:
    LLM_CALLS.labels(model=model, agent_name=agent_name, status=status).inc()


def record_llm_tokens(model: str, input_tokens: int = 0, output_tokens: int = 0) -> None:
    if input_tokens:
        LLM_TOKENS.labels(model=model, direction="input").inc(input_tokens)
    if output_tokens:
        LLM_TOKENS.labels(model=model, direction="output").inc(output_tokens)


def record_error(component: str, error_type: str) -> None:
    ERRORS.labels(component=component, error_type=error_type).inc()


def record_memory_op(store: str, operation: str, status: str = "success") -> None:
    MEMORY_OPERATIONS.labels(store=store, operation=operation, status=status).inc()
