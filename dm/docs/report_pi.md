# Отчёт по ПИ: Мультиагентная система FinAgent

**Тема**: Проектирование и реализация мультиагентной AI-системы  
**Выполнил**: 1 человек (соло)  
**Репозиторий**: [ссылка на GitHub репозиторий]  
**Дата**: Апрель 2026

---

## 1. Ход работы

### 1.1 Цель проекта

Спроектировать и реализовать мультиагентную систему финансовой аналитики (FinAgent), объединяющую 5 специализированных AI-агентов для комплексного анализа финансовых инструментов в реальном времени.

### 1.2 Этапы реализации

| # | Этап | Артефакт | Статус |
|---|------|----------|--------|
| 1 | Формирование продуктового видения | `docs/product_vision.md` | ✅ Выполнен |
| 2 | Проектирование архитектуры | Выбор стека, диаграммы | ✅ Выполнен |
| 3 | Настройка инфраструктуры | `docker-compose.yml`, `Dockerfile` | ✅ Выполнен |
| 4 | Реализация инструментов | `src/tools/` (3 файла) | ✅ Выполнен |
| 5 | Разработка системы памяти | `src/memory/` (ChromaDB + Redis) | ✅ Выполнен |
| 6 | Реализация агентов | `src/agents/` (5 агентов + оркестратор) | ✅ Выполнен |
| 7 | Разработка UI | `src/app.py` (Streamlit + прогресс + кэш) | ✅ Выполнен |
| 8 | Система оценки | `src/evals/` (eval_suite + benchmarks) | ✅ Выполнен |
| 9 | Observability | Prometheus + Grafana + structlog | ✅ Выполнен |
| 10 | Развёртывание и отладка | Docker Compose, исправление реальных ошибок | ✅ Выполнен |
| 11 | Оптимизация производительности | ~66 сек → 27 сек (-60%) | ✅ Выполнен |

---

## 2. Архитектурный стиль

### 2.1 Обоснование: Pipeline с оркестратором

Выбран архитектурный стиль **Pipeline (Pipes and Filters)** с центральным оркестратором:

**Почему Pipeline:**
- Чёткий последовательный поток данных: сбор → анализ → рекомендация
- Каждый агент (фильтр) трансформирует данные и передаёт дальше
- Параллелизм на этапе сбора данных (News + Market одновременно)

**Почему не чистый Pipeline:**
- Добавлен оркестратор для координации (парсинг запроса, компиляция отчёта)
- Промежуточные результаты сохраняются в shared state (`AgentState`)

**Альтернативные архитектуры:**

| Архитектура | Описание | Причина отказа |
|------------|----------|---------------|
| Blackboard | Все агенты пишут на общую "доску" | Сложнее контролировать порядок выполнения |
| Peer-to-peer | Агенты общаются напрямую | Хаотичный обмен сообщениями, сложно дебажить |
| Hierarchical | Строгая иерархия (менеджер → подчинённые) | Избыточно для 5 агентов |
| Market-based | Агенты "торгуют" задачами | Overcomplicated для данной задачи |

### 2.2 Нотация описания

Использованы:
- **Текстовые ASCII-диаграммы** — для быстрой визуализации потоков данных
- **Таблицы** — для сравнительного анализа технологий
- **Mermaid** (в product_vision.md) — для интерактивных диаграмм

---

## 3. Детали реализации

### 3.1 Структура проекта

```
dm/
├── docs/                        # Документация
│   ├── product_vision.md        # Продуктовый документ (13 пунктов canvas)
│   ├── report_urpo.md           # Отчёт УРПО
│   └── report_pi.md             # Данный отчёт
├── src/
│   ├── agents/                  # Агенты LangGraph
│   │   ├── state.py             # AgentState (TypedDict + Annotated)
│   │   ├── orchestrator.py      # StateGraph, run_analysis()
│   │   ├── news_agent.py        # RSS + LLM (num_predict=512)
│   │   ├── market_agent.py      # yfinance, без LLM (быстро)
│   │   ├── analysis_agent.py    # LLM анализ (num_predict=600)
│   │   └── portfolio_agent.py   # LLM рекомендация (num_predict=300)
│   ├── memory/
│   │   ├── chroma_store.py      # RAG-память (ChromaDB v2 API)
│   │   └── redis_store.py       # Сессионная память + кэш
│   ├── skills/                  # Семантические .md файлы
│   │   ├── technical_analysis.md
│   │   ├── fundamental_analysis.md
│   │   └── risk_assessment.md
│   ├── prompts/
│   │   └── system_prompts.py    # Системные промпты всех агентов
│   ├── tools/
│   │   ├── market_data.py       # yfinance обёртка + индикаторы
│   │   ├── news_fetcher.py      # RSS парсер (с User-Agent)
│   │   └── chart_generator.py   # Plotly графики
│   ├── evals/
│   │   ├── eval_suite.py        # Тесты качества
│   │   └── benchmarks.json      # Бенчмарки
│   ├── observability/
│   │   ├── metrics.py           # Prometheus метрики
│   │   └── logging.py           # structlog JSON-логи
│   ├── config.py                # Конфигурация
│   └── app.py                   # Streamlit UI (прогресс-бар, Redis-кэш)
├── docker-compose.yml           # 6 сервисов
├── Dockerfile                   # Python 3.11-slim + PYTHONPATH=/app
├── prometheus.yml               # Конфигурация Prometheus
├── requirements.txt             # Python-зависимости
└── .env.example                 # Шаблон переменных окружения
```

### 3.2 LangGraph StateGraph

Ключевое архитектурное решение — использование `StateGraph` из LangGraph:

```python
graph = StateGraph(AgentState)

# Параллельные рёбра: news и market запускаются одновременно
graph.add_edge("parse_query", "news_agent")
graph.add_edge("parse_query", "market_agent")

# Оба сходятся в analysis (LangGraph ожидает оба)
graph.add_edge("news_agent", "analysis_agent")
graph.add_edge("market_agent", "analysis_agent")

# Последовательное выполнение
graph.add_edge("analysis_agent", "portfolio_agent")
graph.add_edge("portfolio_agent", "compile_report")
```

`AgentState` — `TypedDict` с `Annotated[list[str], operator.add]` для поля `errors`, что позволяет параллельным нодам безопасно добавлять ошибки без конфликтов.

### 3.3 Инструменты (Tools)

| Инструмент | Назначение | API |
|-----------|-----------|-----|
| `get_market_data` | Текущая цена, индикаторы (RSI, MACD, BB, SMA) | yfinance |
| `get_price_history` | История цен для графиков | yfinance |
| `fetch_financial_news` | Новости по тикеру | RSS (feedparser + httpx) |
| `fetch_general_market_news` | Общие рыночные новости | RSS |
| `generate_price_chart` | Интерактивные свечные графики | Plotly |

Все инструменты реализованы как `@tool`-декорированные функции LangChain.

### 3.4 Docker Compose — сервисы

| Сервис | Образ | Порт | Назначение |
|--------|-------|------|-----------|
| redis | redis:7-alpine | 6379 | Сессионная память + кэш результатов |
| chromadb | chromadb/chroma | 8000 | Векторная БД (API v2) |
| prometheus | prom/prometheus | 9090 | Сбор метрик |
| grafana | grafana/grafana | 3001 | Дашборды |
| app | Dockerfile | 8501 | FinAgent приложение |

> **Примечание**: Ollama запускается **вне Docker** на хосте для использования Metal GPU (macOS). Контейнер app подключается через `host.docker.internal:11434`. Langfuse исключён из-за размера образа (3+ ГБ) — трейсинг ведётся через structlog.

---

## 4. Оптимизация производительности

В ходе реального тестирования система работала медленно (~5–7 мин). Проведена серия оптимизаций:

| Оптимизация | Экономия | Описание |
|-------------|---------|---------|
| Ollama на хосте (Metal GPU) | ~4× быстрее | Убран контейнерный Ollama (CPU), переключён на `host.docker.internal` |
| Убран LLM из market_agent | ~15–20 сек | Данные форматируются кодом, а не LLM |
| `num_predict` для всех агентов | ~10–15 сек | news=512, analysis=600, portfolio=300 |
| Сокращён контекст skill-файлов | ~5 сек | Берётся первые 400 символов каждого файла |
| Топ-5 новостей вместо 10 | ~5 сек | Уменьшен входной контекст LLM |
| **Итого** | **66 сек → 27 сек** | **−60%** |

Дополнительно добавлен **кэш в Redis** (TTL 5 минут) — повторный запрос возвращается мгновенно (<1 сек).

---

## 5. Проблемы и решения

### Проблема 1: `langgraph.errors.InvalidUpdateError`

**Описание**: При параллельном выполнении news_agent и market_agent оба пытались обновить поле `current_step` в AgentState одновременно.

**Решение**: 
1. Рефакторинг `AgentState` из `dataclass` в `TypedDict`
2. Поле `errors` помечено как `Annotated[list[str], operator.add]` для безопасной конкурентной записи
3. Удалены все обновления `current_step` из параллельных нод

### Проблема 2: Yahoo Finance блокирует RSS-запросы

**Описание**: RSS-фиды Yahoo Finance возвращали HTML (блокировка по User-Agent).

**Решение**: Добавлен `httpx.get()` с заголовком `Mozilla/5.0` перед передачей в `feedparser`.

### Проблема 3: ChromaDB v1 API устарел (HTTP 410)

**Описание**: Новая версия ChromaDB удалила `/api/v1/heartbeat` — возвращает `410 Gone`.

**Решение**: Обновлены все обращения к `/api/v2/heartbeat`. Healthcheck в docker-compose изменён на `NONE` (сервис проверяется снаружи).

### Проблема 4: `No module named 'src'` в Docker

**Описание**: Streamlit добавляет директорию скрипта в `sys.path`, но не корень проекта. Импорты вида `from src.config import ...` не работали.

**Решение**: Добавлен `ENV PYTHONPATH=/app` в `Dockerfile` и переменная окружения в `docker-compose.yml`.

### Проблема 5: Нехватка места на диске (96%)

**Описание**: При скачивании образов Docker VM заполнил диск до 96%, система зависла с ошибкой `no space left on device`.

**Решение**: 
- Удалён Docker.raw (19 ГБ частично скачанных образов)
- Очищены Homebrew cache (1.3 ГБ), pip cache (197 МБ), ShipIt cache (800 МБ)
- Исключён образ Langfuse (3+ ГБ) из docker-compose.yml

### Проблема 6: Ollama внутри Docker — медленный инференс

**Описание**: Ollama в Docker работал на CPU без GPU-ускорения — анализ занимал 5–7 минут.

**Решение**: Ollama вынесен на хост macOS, где использует Metal GPU. Скорость возросла в 10–20 раз.

### Проблема 7: Согласование данных между агентами

**Описание**: TypedDict-стейт требует `state.get()` вместо атрибутного доступа `state.field`.

**Решение**: Все агенты переписаны с `state.field` на `state.get("field", default)`.

---

## 6. Выбор стека — аргументация

### Python vs TypeScript

| Критерий | Python | TypeScript |
|----------|--------|-----------|
| ML/AI экосистема | Лучшая (LangChain, HuggingFace) | Растущая, но слабее |
| LangGraph | Первоклассная поддержка | LangGraph.js менее зрелый |
| Data processing | pandas, numpy | Менее удобно |
| Streamlit | Только Python | Не поддерживается |

**Вердикт**: Python — безальтернативный выбор для AI/ML проекта с LangGraph.

### LangGraph vs CrewAI vs AutoGen

| Критерий | LangGraph | CrewAI | AutoGen |
|----------|-----------|--------|---------|
| Контроль над графом | Полный | Абстрагирован | Ограничен |
| Параллелизм | Да (fan-out/fan-in) | Да | Да |
| State management | Встроенный TypedDict | Ограниченный | Через memory |
| Кастомизация | Высокая | Средняя | Средняя |

**Вердикт**: LangGraph — максимальная гибкость при достаточной простоте.

---

## 7. Ссылки и ресурсы

- **Репозиторий**: [GitHub URL]
- **Product Vision**: `docs/product_vision.md`
- **Отчёт УРПО**: `docs/report_urpo.md`
- **LangGraph Docs**: https://langchain-ai.github.io/langgraph/
- **Ollama**: https://ollama.ai/
- **ChromaDB Docs**: https://docs.trychroma.com/
- **Prometheus Docs**: https://prometheus.io/docs/
- **Streamlit Docs**: https://docs.streamlit.io/

---

*Отчёт подготовлен: Апрель 2026*
