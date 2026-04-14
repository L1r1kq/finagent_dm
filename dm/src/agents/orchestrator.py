from __future__ import annotations

import re
import structlog
from typing import Any
from langgraph.graph import StateGraph, START, END

from src.agents.state import AgentState
from src.agents.news_agent import news_agent_node
from src.agents.market_agent import market_agent_node
from src.agents.analysis_agent import analysis_agent_node
from src.agents.portfolio_agent import portfolio_agent_node
from src.memory.chroma_store import get_chroma_memory
from src.memory.redis_store import get_session_memory

logger = structlog.get_logger(__name__)

COMMON_TICKERS = {
    "apple": "AAPL", "aapl": "AAPL",
    "google": "GOOGL", "alphabet": "GOOGL", "googl": "GOOGL",
    "microsoft": "MSFT", "msft": "MSFT",
    "amazon": "AMZN", "amzn": "AMZN",
    "tesla": "TSLA", "tsla": "TSLA",
    "meta": "META", "facebook": "META",
    "nvidia": "NVDA", "nvda": "NVDA",
    "netflix": "NFLX", "nflx": "NFLX",
    "сбербанк": "SBER.ME", "сбер": "SBER.ME",
    "газпром": "GAZP.ME",
    "яндекс": "YNDX",
}


def _extract_ticker(query: str) -> str:
    """Heuristically extract a ticker symbol from a user query."""
    upper_words = re.findall(r"\b[A-Z]{1,5}\b", query)
    if upper_words:
        return upper_words[0]

    lower_query = query.lower()
    for name, ticker in COMMON_TICKERS.items():
        if name in lower_query:
            return ticker

    words = query.split()
    for w in words:
        clean = w.strip(".,!?\"'()").upper()
        if 1 <= len(clean) <= 5 and clean.isalpha():
            return clean

    return "AAPL"


def parse_query_node(state: AgentState) -> dict:
    """Extract ticker and intent from user query."""
    ticker = _extract_ticker(state.get("query", ""))
    logger.info("orchestrator.parse", query=state.get("query"), ticker=ticker)
    return {"ticker": ticker}


def compile_report_node(state: AgentState) -> dict:
    """Compile the final report from all agent outputs."""
    ticker = state.get("ticker", "N/A")
    logger.info("orchestrator.compile", ticker=ticker)

    news_result = state.get("news_result") or {}
    market_result = state.get("market_result") or {}
    errors = state.get("errors") or []

    news_section = "Новостей не найдено."
    if news_result and not news_result.get("error"):
        news_section = news_result.get(
            "llm_summary",
            f"Найдено {news_result.get('total_articles', 0)} новостей.",
        )

    market_section = "Рыночные данные недоступны."
    if market_result and not market_result.get("error"):
        market_section = market_result.get("llm_summary", "Данные получены.")
        price = market_result.get("price", {})
        if price:
            market_section = (
                f"**Цена**: ${price.get('current', 'N/A')} "
                f"({price.get('change_pct', 0):+.2f}%)\n\n"
                + market_section
            )

    analysis_section = state.get("analysis_result") or "Анализ не выполнен."
    portfolio_section = state.get("portfolio_result") or "Рекомендация не сформирована."

    company_name = market_result.get("company_name", "")
    title = f"{company_name} ({ticker})" if company_name else ticker

    report = (
        f"# Анализ {title}\n\n"
        f"## Новостной фон\n{news_section}\n\n"
        f"## Рыночные данные\n{market_section}\n\n"
        f"## Технический и фундаментальный анализ\n{analysis_section}\n\n"
        f"## Инвестиционная рекомендация\n{portfolio_section}\n\n"
        "---\n"
        "*Данный анализ сгенерирован AI-системой FinAgent и "
        "не является инвестиционной рекомендацией.*"
    )

    if errors:
        report += "\n\n### Предупреждения\n" + "".join(f"- {e}\n" for e in errors)

    try:
        chroma = get_chroma_memory()
        chroma.store_analysis(
            ticker=ticker,
            analysis_type="full_report",
            content=report,
            metadata={"query": state.get("query", "")},
        )
    except Exception as e:
        logger.warning("orchestrator.chroma_store_failed", error=str(e))

    try:
        session = get_session_memory(state.get("session_id", "default"))
        session.store_agent_result("final_report", {"ticker": ticker, "report": report})
    except Exception as e:
        logger.warning("orchestrator.redis_store_failed", error=str(e))

    logger.info("orchestrator.report_compiled", ticker=ticker)
    return {"final_report": report}


def build_graph() -> StateGraph:
    """Construct the LangGraph agent pipeline.

    Flow:
        parse_query -> [news_agent, market_agent] -> analysis_agent -> portfolio_agent -> compile_report
    """
    graph = StateGraph(AgentState)

    graph.add_node("parse_query", parse_query_node)
    graph.add_node("news_agent", news_agent_node)
    graph.add_node("market_agent", market_agent_node)
    graph.add_node("analysis_agent", analysis_agent_node)
    graph.add_node("portfolio_agent", portfolio_agent_node)
    graph.add_node("compile_report", compile_report_node)

    graph.add_edge(START, "parse_query")
    graph.add_edge("parse_query", "news_agent")
    graph.add_edge("parse_query", "market_agent")
    graph.add_edge("news_agent", "analysis_agent")
    graph.add_edge("market_agent", "analysis_agent")
    graph.add_edge("analysis_agent", "portfolio_agent")
    graph.add_edge("portfolio_agent", "compile_report")
    graph.add_edge("compile_report", END)

    return graph


def create_agent():
    """Create a compiled LangGraph agent ready for invocation."""
    graph = build_graph()
    return graph.compile()


async def run_analysis(query: str, session_id: str = "default") -> dict[str, Any]:
    """High-level entry point: run the full analysis pipeline.

    Returns a dict with the final report and intermediate results.
    """
    agent = create_agent()
    initial_state: AgentState = {
        "query": query,
        "session_id": session_id,
        "errors": [],
    }

    logger.info("orchestrator.run_start", query=query, session_id=session_id)
    result = await agent.ainvoke(initial_state)  # type: ignore[arg-type]
    logger.info("orchestrator.run_done", query=query)

    return {
        "report": result.get("final_report", ""),
        "ticker": result.get("ticker", ""),
        "news": result.get("news_result", {}),
        "market": result.get("market_result", {}),
        "price_history": result.get("price_history", {}),
        "analysis": result.get("analysis_result", ""),
        "portfolio": result.get("portfolio_result", ""),
        "errors": result.get("errors", []),
    }
