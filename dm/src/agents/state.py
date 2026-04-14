from __future__ import annotations

import operator
from typing import Annotated, Any
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared state flowing through the LangGraph agent pipeline.

    Fields updated by parallel nodes (news_agent + market_agent) must use
    Annotated with a reducer so LangGraph can merge concurrent writes.
    """

    query: str
    ticker: str

    news_result: dict[str, Any]
    market_result: dict[str, Any]
    price_history: dict[str, Any]
    analysis_result: str
    portfolio_result: str
    final_report: str

    # errors is appended by multiple parallel nodes → use list-concat reducer
    errors: Annotated[list[str], operator.add]

    messages: list[dict[str, str]]
    session_id: str
