from __future__ import annotations

import structlog

from src.agents.state import AgentState
from src.tools.market_data import get_market_data, get_price_history

logger = structlog.get_logger(__name__)


def _format_market_summary(market_data: dict) -> str:
    """Format market data into a readable summary without LLM."""
    price = market_data.get("price", {})
    ind = market_data.get("indicators", {})
    fun = market_data.get("fundamentals", {})

    rsi = ind.get("rsi_14")
    rsi_signal = "перекуплен" if rsi and rsi > 70 else ("перепродан" if rsi and rsi < 30 else "нейтральный")

    macd = ind.get("macd", 0) or 0
    macd_sig = ind.get("macd_signal", 0) or 0
    macd_trend = "бычий" if macd > macd_sig else "медвежий"

    sma50 = ind.get("sma_50")
    sma200 = ind.get("sma_200")
    current = price.get("current", 0) or 0
    trend = "выше обеих SMA (восходящий тренд)" if (sma50 and sma200 and current > sma50 and current > sma200) \
        else ("ниже обеих SMA (нисходящий тренд)" if (sma50 and sma200 and current < sma50 and current < sma200) \
        else "между SMA (боковой тренд)")

    return (
        f"**Цена**: ${current} ({price.get('change_pct', 0):+.2f}%), "
        f"объём {price.get('volume', 0):,}\n\n"
        f"**Технические индикаторы:**\n"
        f"- RSI(14): {rsi} — {rsi_signal}\n"
        f"- MACD: {macd:.3f} / Сигнал: {macd_sig:.3f} — тренд {macd_trend}\n"
        f"- SMA50: {sma50} | SMA200: {sma200} — цена {trend}\n"
        f"- Боллинджер: {ind.get('bb_lower')} / {ind.get('bb_middle')} / {ind.get('bb_upper')}\n\n"
        f"**Фундаментал:**\n"
        f"- P/E: {fun.get('pe_ratio')} | Beta: {fun.get('beta')}\n"
        f"- Market Cap: ${fun.get('market_cap', 0):,}\n"
        f"- 52w: {fun.get('fifty_two_week_low')} – {fun.get('fifty_two_week_high')}\n"
        f"- Дивиденд: {fun.get('dividend_yield', 0):.2%}"
    )


def market_agent_node(state: AgentState) -> dict:
    """LangGraph node: fetch market data and compute technical indicators."""
    ticker = state.get("ticker", "AAPL")
    logger.info("market_agent.start", ticker=ticker)

    try:
        market_data = get_market_data.invoke({"ticker": ticker})

        if "error" in market_data:
            return {
                "market_result": market_data,
                "errors": [f"MarketAgent: {market_data['error']}"],
            }

        history = get_price_history.invoke({"ticker": ticker, "period": "6mo"})

        # Format without LLM — saves 15-20 seconds per analysis
        market_data["llm_summary"] = _format_market_summary(market_data)

        logger.info("market_agent.done", ticker=ticker)
        return {
            "market_result": market_data,
            "price_history": history,
        }

    except Exception as e:
        logger.error("market_agent.error", ticker=ticker, error=str(e))
        return {
            "market_result": {"error": str(e)},
            "errors": [f"MarketAgent: {e}"],
        }
