from __future__ import annotations

import structlog
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.state import AgentState
from src.prompts.system_prompts import PORTFOLIO_AGENT_PROMPT
from src.config import settings

logger = structlog.get_logger(__name__)


def portfolio_agent_node(state: AgentState) -> dict:
    """LangGraph node: generate buy/hold/sell recommendation."""
    ticker = state.get("ticker", "AAPL")
    logger.info("portfolio_agent.start", ticker=ticker)

    try:
        llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.3,
            num_predict=300,
        )

        analysis = (state.get("analysis_result") or "Данные анализа отсутствуют.")[:1000]
        prompt = (
            f"На основе анализа {ticker} дай рекомендацию BUY/HOLD/SELL.\n\n"
            f"{analysis}\n\n"
            "Ответ: рекомендация, уровни входа/стоп-лосс, горизонт. Максимум 100 слов."
        )

        messages = [
            SystemMessage(content=PORTFOLIO_AGENT_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = llm.invoke(messages)

        logger.info("portfolio_agent.done", ticker=ticker)
        return {"portfolio_result": response.content}

    except Exception as e:
        logger.error("portfolio_agent.error", ticker=ticker, error=str(e))
        return {
            "portfolio_result": f"Ошибка портфельного анализа: {e}",
            "errors": [f"PortfolioAgent: {e}"],
        }
