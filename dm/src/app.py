from __future__ import annotations

import asyncio
import uuid
import json
import hashlib
import streamlit as st
from datetime import datetime

st.set_page_config(
    page_title="FinAgent — Финансовый аналитик",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CACHE_TTL_SECONDS = 300  # 5 minutes


def _get_session_id() -> str:
    if "session_id" not in st.session_state:
        st.session_state.session_id = str(uuid.uuid4())[:8]
    return st.session_state.session_id


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "analyses" not in st.session_state:
        st.session_state.analyses = {}


def _cache_key(query: str) -> str:
    return f"finagent:cache:{hashlib.md5(query.lower().strip().encode()).hexdigest()}"


def _get_cached(query: str) -> dict | None:
    try:
        from src.memory.redis_store import get_session_memory
        mem = get_session_memory("cache")
        import redis as _redis
        r = _redis.from_url("redis://redis:6379/0", socket_connect_timeout=1)
        val = r.get(_cache_key(query))
        if val:
            return json.loads(val)
    except Exception:
        pass
    return None


def _set_cached(query: str, result: dict) -> None:
    try:
        import redis as _redis
        r = _redis.from_url("redis://redis:6379/0", socket_connect_timeout=1)
        r.setex(_cache_key(query), CACHE_TTL_SECONDS, json.dumps(result, ensure_ascii=False, default=str))
    except Exception:
        pass


def _render_sidebar() -> None:
    with st.sidebar:
        st.title("FinAgent")
        st.caption("Мультиагентная система финансовой аналитики")

        st.divider()
        st.subheader("Быстрый анализ")

        popular = ["AAPL", "GOOGL", "MSFT", "TSLA", "NVDA", "AMZN"]
        cols = st.columns(3)
        for i, ticker in enumerate(popular):
            with cols[i % 3]:
                if st.button(ticker, key=f"quick_{ticker}", use_container_width=True):
                    st.session_state.quick_ticker = ticker

        st.divider()
        st.subheader("О системе")
        st.markdown(
            "**Агенты:**\n"
            "- NewsAgent\n"
            "- MarketDataAgent\n"
            "- AnalysisAgent\n"
            "- PortfolioAgent\n\n"
            "**LLM:** Llama 3.2 1B (Ollama)\n\n"
            "**Память:** ChromaDB + Redis"
        )

        st.divider()
        if st.button("Очистить историю", use_container_width=True):
            st.session_state.messages = []
            st.session_state.analyses = {}
            st.rerun()


def _render_chat() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])


async def _run_analysis(query: str) -> dict:
    from src.agents.orchestrator import run_analysis
    return await run_analysis(query=query, session_id=_get_session_id())


def _handle_analysis_result(result: dict) -> None:
    if result.get("price_history") and not result["price_history"].get("error"):
        from src.tools.chart_generator import build_chart_from_market_data
        chart = build_chart_from_market_data(result["price_history"])
        if chart:
            st.plotly_chart(chart, use_container_width=True)

    st.markdown(result.get("report", "Отчёт не сформирован"))

    ticker = result.get("ticker", "")
    if ticker:
        st.session_state.analyses[ticker] = {
            "result": result,
            "timestamp": datetime.now().isoformat(),
        }


def _run_with_progress(query: str) -> dict:
    """Run analysis with live progress steps shown to user."""
    cached = _get_cached(query)
    if cached:
        st.success("⚡ Результат из кэша (< 1 сек)")
        return cached

    steps = [
        ("🔍 Извлекаю тикер из запроса...", 0.05),
        ("📰 Загружаю новости...", 0.30),
        ("📈 Получаю рыночные данные и индикаторы...", 0.55),
        ("🧠 LLM анализирует данные...", 0.75),
        ("💼 Формирую инвестиционную рекомендацию...", 0.90),
        ("📋 Компилирую отчёт...", 0.98),
    ]

    progress = st.progress(0.0)
    status = st.empty()

    import threading

    result_container: list[dict] = []
    error_container: list[Exception] = []

    def run_in_thread():
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            res = loop.run_until_complete(_run_analysis(query))
            result_container.append(res)
        except Exception as e:
            error_container.append(e)
        finally:
            loop.close()

    thread = threading.Thread(target=run_in_thread, daemon=True)
    thread.start()

    import time
    step_idx = 0
    elapsed = 0.0
    step_durations = [2, 35, 15, 25, 15, 3]  # approx seconds per step

    while thread.is_alive():
        if step_idx < len(steps):
            label, prog = steps[step_idx]
            status.markdown(f"**{label}**")
            progress.progress(prog)
            time.sleep(min(step_durations[step_idx], 2))
            elapsed += 2
            # advance step based on elapsed
            cumulative = 0
            for i, d in enumerate(step_durations):
                cumulative += d
                if elapsed <= cumulative:
                    step_idx = i
                    break
            else:
                step_idx = len(steps) - 1

        time.sleep(0.5)

    thread.join()

    progress.progress(1.0)
    status.empty()

    if error_container:
        raise error_container[0]

    result = result_container[0] if result_container else {}
    _set_cached(query, result)
    return result


def main() -> None:
    _init_state()
    _render_sidebar()

    st.title("Финансовый аналитик")
    st.markdown("Введите тикер или вопрос для анализа. Например: *Проанализируй AAPL* или *Что происходит с Tesla?*")

    _render_chat()

    quick_ticker = st.session_state.pop("quick_ticker", None)
    prompt = st.chat_input("Введите запрос...")

    query = None
    if quick_ticker:
        query = f"Проанализируй {quick_ticker}"
    elif prompt:
        query = prompt

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                result = _run_with_progress(query)
                _handle_analysis_result(result)
                report = result.get("report", "Не удалось сформировать отчёт.")
                st.session_state.messages.append({"role": "assistant", "content": report})
            except Exception as e:
                error_msg = f"Произошла ошибка: {e}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})


if __name__ == "__main__":
    main()
