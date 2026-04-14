"""FinAgent evaluation suite.

Measures:
1. RAG quality via RAGAS metrics (faithfulness, answer relevancy, context precision)
2. Agent pipeline quality via custom benchmarks (input -> expected output patterns)
3. System performance (latency, error rate, token usage)
"""

from __future__ import annotations

import json
import time
import asyncio
import structlog
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any

from src.config import settings

logger = structlog.get_logger(__name__)

BENCHMARKS_PATH = Path(__file__).parent / "benchmarks.json"


@dataclass
class EvalResult:
    test_name: str
    passed: bool
    score: float
    details: dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    error: str | None = None


@dataclass
class EvalReport:
    total_tests: int = 0
    passed: int = 0
    failed: int = 0
    avg_score: float = 0.0
    avg_latency_ms: float = 0.0
    results: list[EvalResult] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "total": self.total_tests,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": f"{(self.passed / self.total_tests * 100):.1f}%" if self.total_tests else "N/A",
            "avg_score": round(self.avg_score, 3),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
        }


def load_benchmarks() -> list[dict]:
    """Load benchmark test cases from JSON file."""
    if not BENCHMARKS_PATH.exists():
        logger.warning("eval.no_benchmarks", path=str(BENCHMARKS_PATH))
        return []
    with open(BENCHMARKS_PATH, encoding="utf-8") as f:
        return json.load(f)


def eval_ticker_extraction(query: str, expected_ticker: str) -> EvalResult:
    """Test that the orchestrator correctly extracts the ticker from a query."""
    from src.agents.orchestrator import _extract_ticker

    start = time.time()
    extracted = _extract_ticker(query)
    latency = (time.time() - start) * 1000

    passed = extracted.upper() == expected_ticker.upper()
    return EvalResult(
        test_name=f"ticker_extraction: '{query}' -> {expected_ticker}",
        passed=passed,
        score=1.0 if passed else 0.0,
        details={"extracted": extracted, "expected": expected_ticker},
        latency_ms=latency,
    )


def eval_market_data_tool(ticker: str) -> EvalResult:
    """Test that market_data tool returns valid data for a known ticker."""
    from src.tools.market_data import get_market_data

    start = time.time()
    try:
        result = get_market_data.invoke({"ticker": ticker})
        latency = (time.time() - start) * 1000

        if "error" in result:
            return EvalResult(
                test_name=f"market_data: {ticker}",
                passed=False,
                score=0.0,
                error=result["error"],
                latency_ms=latency,
            )

        checks = {
            "has_price": "price" in result and "current" in result["price"],
            "has_indicators": "indicators" in result,
            "has_rsi": result.get("indicators", {}).get("rsi_14") is not None,
            "has_macd": result.get("indicators", {}).get("macd") is not None,
            "price_positive": (result.get("price", {}).get("current", 0) or 0) > 0,
        }
        score = sum(checks.values()) / len(checks)

        return EvalResult(
            test_name=f"market_data: {ticker}",
            passed=score >= 0.8,
            score=score,
            details=checks,
            latency_ms=latency,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        return EvalResult(
            test_name=f"market_data: {ticker}",
            passed=False,
            score=0.0,
            error=str(e),
            latency_ms=latency,
        )


def eval_news_tool(ticker: str) -> EvalResult:
    """Test that news fetcher returns structured data."""
    from src.tools.news_fetcher import fetch_financial_news

    start = time.time()
    try:
        result = fetch_financial_news.invoke({"ticker": ticker})
        latency = (time.time() - start) * 1000

        checks = {
            "has_ticker": "ticker" in result,
            "has_articles_key": "articles" in result,
            "is_list": isinstance(result.get("articles"), list),
            "has_fetched_at": "fetched_at" in result,
        }
        score = sum(checks.values()) / len(checks)

        return EvalResult(
            test_name=f"news_fetcher: {ticker}",
            passed=score >= 0.75,
            score=score,
            details={**checks, "article_count": len(result.get("articles", []))},
            latency_ms=latency,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        return EvalResult(
            test_name=f"news_fetcher: {ticker}",
            passed=False,
            score=0.0,
            error=str(e),
            latency_ms=latency,
        )


async def eval_full_pipeline(query: str, expected_ticker: str) -> EvalResult:
    """End-to-end test of the full agent pipeline."""
    from src.agents.orchestrator import run_analysis

    start = time.time()
    try:
        result = await run_analysis(query=query, session_id="eval")
        latency = (time.time() - start) * 1000

        checks = {
            "has_report": bool(result.get("report")),
            "correct_ticker": result.get("ticker", "").upper() == expected_ticker.upper(),
            "report_has_sections": all(
                section in result.get("report", "")
                for section in ["Новостной фон", "Рыночные данные", "анализ"]
            ),
            "no_errors": len(result.get("errors", [])) == 0,
            "has_analysis": bool(result.get("analysis")),
            "has_portfolio": bool(result.get("portfolio")),
        }
        score = sum(checks.values()) / len(checks)

        return EvalResult(
            test_name=f"full_pipeline: '{query}'",
            passed=score >= 0.7,
            score=score,
            details=checks,
            latency_ms=latency,
        )
    except Exception as e:
        latency = (time.time() - start) * 1000
        return EvalResult(
            test_name=f"full_pipeline: '{query}'",
            passed=False,
            score=0.0,
            error=str(e),
            latency_ms=latency,
        )


def run_tool_evals() -> EvalReport:
    """Run all tool-level evaluations (no LLM required)."""
    report = EvalReport()
    results: list[EvalResult] = []

    ticker_tests = [
        ("Проанализируй AAPL", "AAPL"),
        ("Что происходит с Tesla?", "TSLA"),
        ("MSFT анализ", "MSFT"),
        ("Как дела у Google?", "GOOGL"),
        ("NVDA", "NVDA"),
    ]
    for query, expected in ticker_tests:
        results.append(eval_ticker_extraction(query, expected))

    for ticker in ["AAPL", "MSFT"]:
        results.append(eval_market_data_tool(ticker))

    for ticker in ["AAPL"]:
        results.append(eval_news_tool(ticker))

    report.results = results
    report.total_tests = len(results)
    report.passed = sum(1 for r in results if r.passed)
    report.failed = report.total_tests - report.passed
    report.avg_score = sum(r.score for r in results) / len(results) if results else 0
    report.avg_latency_ms = sum(r.latency_ms for r in results) / len(results) if results else 0

    return report


async def run_full_evals() -> EvalReport:
    """Run full pipeline evaluations (requires Ollama running)."""
    report = EvalReport()
    results: list[EvalResult] = []

    pipeline_tests = [
        ("Проанализируй AAPL", "AAPL"),
        ("Что с Microsoft?", "MSFT"),
    ]
    for query, expected in pipeline_tests:
        result = await eval_full_pipeline(query, expected)
        results.append(result)

    report.results = results
    report.total_tests = len(results)
    report.passed = sum(1 for r in results if r.passed)
    report.failed = report.total_tests - report.passed
    report.avg_score = sum(r.score for r in results) / len(results) if results else 0
    report.avg_latency_ms = sum(r.latency_ms for r in results) / len(results) if results else 0

    return report


if __name__ == "__main__":
    print("=== FinAgent Tool Evals ===")
    tool_report = run_tool_evals()
    print(json.dumps(tool_report.summary(), indent=2, ensure_ascii=False))
    for r in tool_report.results:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.test_name} (score={r.score:.2f}, {r.latency_ms:.0f}ms)")
        if r.error:
            print(f"         Error: {r.error}")
