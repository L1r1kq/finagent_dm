from __future__ import annotations

import structlog
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.agents.state import AgentState
from src.prompts.system_prompts import NEWS_AGENT_PROMPT
from src.tools.news_fetcher import fetch_financial_news
from src.config import settings

logger = structlog.get_logger(__name__)


def news_agent_node(state: AgentState) -> dict:
    """LangGraph node: fetch and summarize financial news for the ticker."""
    ticker = state.get("ticker", "AAPL")
    logger.info("news_agent.start", ticker=ticker)

    try:
        news_data = fetch_financial_news.invoke({"ticker": ticker})

        if not news_data.get("articles"):
            return {"news_result": news_data}

        articles_text = ""
        for i, article in enumerate(news_data["articles"], 1):
            articles_text += (
                f"\n{i}. **{article['title']}**\n"
                f"   Источник: {article['source']}\n"
                f"   Дата: {article['published']}\n"
                f"   {article['summary']}\n"
            )

        llm = ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.3,
            num_predict=512,
        )

        # Limit to top 5 articles to reduce context size
        top_articles = news_data["articles"][:5]
        articles_text = ""
        for i, article in enumerate(top_articles, 1):
            articles_text += (
                f"\n{i}. {article['title']} ({article['source']})\n"
                f"   {article['summary'][:200]}\n"
            )

        messages = [
            SystemMessage(content=NEWS_AGENT_PROMPT),
            HumanMessage(
                content=(
                    f"Новости по {ticker} (топ-5):\n{articles_text}\n\n"
                    "Дай краткую общую оценку новостного фона: тональность (позитивная/негативная/нейтральная), "
                    "ключевые темы, влияние на акцию. Максимум 150 слов."
                )
            ),
        ]

        response = llm.invoke(messages)
        news_data["llm_summary"] = response.content

        logger.info("news_agent.done", ticker=ticker, articles=len(news_data["articles"]))
        return {"news_result": news_data}

    except Exception as e:
        logger.error("news_agent.error", ticker=ticker, error=str(e))
        return {
            "news_result": {"error": str(e)},
            "errors": [f"NewsAgent: {e}"],
        }
