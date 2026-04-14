from __future__ import annotations

import yfinance as yf
import pandas as pd
from langchain_core.tools import tool

from src.config import settings


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


def _compute_macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> dict[str, pd.Series]:
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return {"macd": macd_line, "signal": signal_line, "histogram": histogram}


def _compute_bollinger(
    series: pd.Series, period: int = 20, std_dev: int = 2
) -> dict[str, pd.Series]:
    sma = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    return {
        "upper": sma + std_dev * std,
        "middle": sma,
        "lower": sma - std_dev * std,
    }


@tool
def get_market_data(ticker: str) -> dict:
    """Получить рыночные данные и технические индикаторы для указанного тикера.

    Args:
        ticker: Биржевой тикер (например, AAPL, MSFT, GOOGL)

    Returns:
        Словарь с ценовыми данными, индикаторами и информацией о компании
    """
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(
            period=settings.MARKET_DATA_PERIOD,
            interval=settings.MARKET_DATA_INTERVAL,
        )

        if hist.empty:
            return {"error": f"Нет данных для тикера {ticker}"}

        info = stock.info
        close = hist["Close"]

        rsi = _compute_rsi(close)
        macd_data = _compute_macd(close)
        bb = _compute_bollinger(close)

        latest = hist.iloc[-1]
        prev = hist.iloc[-2] if len(hist) > 1 else latest
        change_pct = ((latest["Close"] - prev["Close"]) / prev["Close"]) * 100

        return {
            "ticker": ticker.upper(),
            "company_name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "price": {
                "current": round(latest["Close"], 2),
                "open": round(latest["Open"], 2),
                "high": round(latest["High"], 2),
                "low": round(latest["Low"], 2),
                "volume": int(latest["Volume"]),
                "change_pct": round(change_pct, 2),
            },
            "fundamentals": {
                "market_cap": info.get("marketCap"),
                "pe_ratio": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "pb_ratio": info.get("priceToBook"),
                "ps_ratio": info.get("priceToSalesTrailing12Months"),
                "dividend_yield": info.get("dividendYield"),
                "beta": info.get("beta"),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
            },
            "indicators": {
                "rsi_14": round(rsi.iloc[-1], 2) if not rsi.empty else None,
                "macd": round(macd_data["macd"].iloc[-1], 4),
                "macd_signal": round(macd_data["signal"].iloc[-1], 4),
                "macd_histogram": round(macd_data["histogram"].iloc[-1], 4),
                "sma_50": round(close.rolling(50).mean().iloc[-1], 2)
                if len(close) >= 50
                else None,
                "sma_200": round(close.rolling(200).mean().iloc[-1], 2)
                if len(close) >= 200
                else None,
                "ema_12": round(
                    close.ewm(span=12, adjust=False).mean().iloc[-1], 2
                ),
                "ema_26": round(
                    close.ewm(span=26, adjust=False).mean().iloc[-1], 2
                ),
                "bb_upper": round(bb["upper"].iloc[-1], 2),
                "bb_middle": round(bb["middle"].iloc[-1], 2),
                "bb_lower": round(bb["lower"].iloc[-1], 2),
            },
            "history_summary": {
                "period": settings.MARKET_DATA_PERIOD,
                "data_points": len(hist),
                "period_high": round(close.max(), 2),
                "period_low": round(close.min(), 2),
                "period_avg": round(close.mean(), 2),
            },
        }
    except Exception as e:
        return {"error": f"Ошибка получения данных для {ticker}: {str(e)}"}


@tool
def get_price_history(ticker: str, period: str = "3mo") -> dict:
    """Получить историю цен для построения графика.

    Args:
        ticker: Биржевой тикер
        period: Период данных (1mo, 3mo, 6mo, 1y, 2y, 5y)

    Returns:
        Словарь с историческими данными (даты, OHLCV)
    """
    try:
        stock = yf.Ticker(ticker)
        hist = stock.history(period=period, interval="1d")

        if hist.empty:
            return {"error": f"Нет данных для тикера {ticker}"}

        return {
            "ticker": ticker.upper(),
            "period": period,
            "dates": hist.index.strftime("%Y-%m-%d").tolist(),
            "open": hist["Open"].round(2).tolist(),
            "high": hist["High"].round(2).tolist(),
            "low": hist["Low"].round(2).tolist(),
            "close": hist["Close"].round(2).tolist(),
            "volume": hist["Volume"].astype(int).tolist(),
        }
    except Exception as e:
        return {"error": str(e)}
