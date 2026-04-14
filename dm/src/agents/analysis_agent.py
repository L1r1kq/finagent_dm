from __future__ import annotations

import structlog
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.state import AgentState
from src.prompts.system_prompts import ANALYSIS_AGENT_PROMPT
from src.config import settings

logger = structlog.get_logger(__name__)

SKILLS_DIR = Path(__file__).parent.parent / "skills"


def _load_skills() -> str:
    """Load skill markdown files — truncated to key sections only."""
    skills_text = ""
    for md_file in sorted(SKILLS_DIR.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        # Take only first 400 chars per file to keep context small
        skills_text += f"\n[{md_file.stem}]: {content[:400]}...\n"
    return skills_text


def analysis_agent_node(state: AgentState) -> dict:
    """LangGraph node: perform technical and fundamental analysis."""
    ticker = state.get("ticker", "AAPL")
    logger.info("analysis_agent.start", ticker=ticker)

    try:
        skills = _load_skills()

        news_summary = ""
        news_result = state.get("news_result") or {}
        market_result = state.get("market_result") or {}

        if news_result and not news_result.get("error"):
            news_summary = news_result.get(
                "llm_summary", f"Найдено {news_result.get('total_articles', 0)} новостей"
            )

        market_summary = ""
        if market_result and not market_result.get("error"):
            market_summary = market_result.get("llm_summary", "")
            indicators = market_result.get("indicators", {})
            fundamentals = market_result.get("fundamentals", {})
            market_summary += (
                f"\n\nИндикаторы: RSI={indicators.get('rsi_14')}, "
                f"MACD={indicators.get('macd')}, "
                f"SMA50={indicators.get('sma_50')}, "
                f"SMA200={indicators.get('sma_200')}, "
                f"BB Upper={indicators.get('bb_upper')}, "
                f"BB Lower={indicators.get('bb_lower')}\n"
                f"Фундаментал: P/E={fundamentals.get('pe_ratio')}, "
                f"Beta={fundamentals.get('beta')}, "
                f"Market Cap={fundamentals.get('market_cap')}"
            )

        llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.3,
            num_predict=600,
        )

        news_short = (news_summary or "нет данных")[:500]
        market_short = (market_summary or "нет данных")[:600]

        prompt = (
            f"Анализ {ticker}. Методологии: {skills}\n\n"
            f"Новости: {news_short}\n\n"
            f"Рынок: {market_short}\n\n"
            "Выдай: 1) Технический сигнал (бычий/медвежий/нейтральный + почему) "
            "2) Фундаментал (оценка P/E, рост) "
            "3) Риски "
            "4) Итог одним предложением. Максимум 200 слов."
        )

        messages = [
            SystemMessage(content=ANALYSIS_AGENT_PROMPT),
            HumanMessage(content=prompt),
        ]

        response = llm.invoke(messages)

        logger.info("analysis_agent.done", ticker=ticker)
        return {"analysis_result": response.content}

    except Exception as e:
        logger.error("analysis_agent.error", ticker=ticker, error=str(e))
        return {
            "analysis_result": f"Ошибка анализа: {e}",
            "errors": [f"AnalysisAgent: {e}"],
        }
