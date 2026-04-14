from __future__ import annotations

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from langchain_core.tools import tool


@tool
def generate_price_chart(
    ticker: str,
    dates: list[str],
    close_prices: list[float],
    volumes: list[int],
    sma_50: list[float] | None = None,
    sma_200: list[float] | None = None,
    bb_upper: list[float] | None = None,
    bb_lower: list[float] | None = None,
) -> go.Figure:
    """Сгенерировать интерактивный график цены с индикаторами.

    Args:
        ticker: Биржевой тикер
        dates: Список дат
        close_prices: Цены закрытия
        volumes: Объёмы торгов
        sma_50: SMA(50) значения
        sma_200: SMA(200) значения
        bb_upper: Верхняя полоса Боллинджера
        bb_lower: Нижняя полоса Боллинджера

    Returns:
        Plotly Figure с графиком
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f"{ticker} — Цена", "Объём"),
        row_heights=[0.7, 0.3],
    )

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=close_prices,
            mode="lines",
            name="Цена закрытия",
            line=dict(width=2),
        ),
        row=1,
        col=1,
    )

    if sma_50:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sma_50,
                mode="lines",
                name="SMA(50)",
                line=dict(dash="dash", width=1),
            ),
            row=1,
            col=1,
        )

    if sma_200:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=sma_200,
                mode="lines",
                name="SMA(200)",
                line=dict(dash="dot", width=1),
            ),
            row=1,
            col=1,
        )

    if bb_upper and bb_lower:
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=bb_upper,
                mode="lines",
                name="BB Upper",
                line=dict(width=0.5),
                opacity=0.3,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=bb_lower,
                mode="lines",
                name="BB Lower",
                line=dict(width=0.5),
                opacity=0.3,
                fill="tonexty",
            ),
            row=1,
            col=1,
        )

    colors = [
        "green" if close_prices[i] >= close_prices[i - 1] else "red"
        for i in range(1, len(close_prices))
    ]
    colors.insert(0, "green")

    fig.add_trace(
        go.Bar(x=dates, y=volumes, name="Объём", marker_color=colors, opacity=0.6),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=f"{ticker} — Технический анализ",
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )

    fig.update_yaxes(title_text="Цена ($)", row=1, col=1)
    fig.update_yaxes(title_text="Объём", row=2, col=1)

    return fig


def build_chart_from_market_data(market_data: dict) -> go.Figure | None:
    """Build a plotly chart from raw market data tool output (non-tool helper)."""
    if "error" in market_data:
        return None

    dates = market_data.get("dates", [])
    close = market_data.get("close", [])
    volume = market_data.get("volume", [])

    if not dates or not close:
        return None

    df = pd.DataFrame({"close": close}, index=range(len(close)))
    sma_50 = df["close"].rolling(50).mean().tolist() if len(close) >= 50 else None
    sma_200 = df["close"].rolling(200).mean().tolist() if len(close) >= 200 else None

    period = 20
    sma_20 = df["close"].rolling(period).mean()
    std_20 = df["close"].rolling(period).std()
    bb_upper = (sma_20 + 2 * std_20).tolist() if len(close) >= period else None
    bb_lower = (sma_20 - 2 * std_20).tolist() if len(close) >= period else None

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(f"{market_data['ticker']} — Цена", "Объём"),
        row_heights=[0.7, 0.3],
    )

    fig.add_trace(
        go.Scatter(x=dates, y=close, mode="lines", name="Цена закрытия", line=dict(width=2)),
        row=1, col=1,
    )

    if sma_50:
        fig.add_trace(
            go.Scatter(x=dates, y=sma_50, mode="lines", name="SMA(50)", line=dict(dash="dash", width=1)),
            row=1, col=1,
        )

    if bb_upper and bb_lower:
        fig.add_trace(
            go.Scatter(x=dates, y=bb_upper, mode="lines", name="BB Upper", line=dict(width=0.5), opacity=0.3),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=dates, y=bb_lower, mode="lines", name="BB Lower", line=dict(width=0.5), opacity=0.3, fill="tonexty"),
            row=1, col=1,
        )

    colors = ["green" if i == 0 or close[i] >= close[i - 1] else "red" for i in range(len(close))]
    fig.add_trace(
        go.Bar(x=dates, y=volume, name="Объём", marker_color=colors, opacity=0.6),
        row=2, col=1,
    )

    fig.update_layout(
        title=f"{market_data['ticker']} — Технический анализ",
        xaxis_rangeslider_visible=False,
        height=600,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Цена ($)", row=1, col=1)
    fig.update_yaxes(title_text="Объём", row=2, col=1)

    return fig
