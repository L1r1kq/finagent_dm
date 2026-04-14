# FinAgent — Мультиагентная система финансовой аналитики

Мультиагентная AI-система для комплексного анализа финансовых рынков. Работает полностью локально с использованием open-source LLM (Llama 3.2 1B через Ollama).

## Архитектура

Система состоит из 5 специализированных агентов, координируемых через LangGraph StateGraph:

```
User Query
    │
    ▼
OrchestratorAgent (парсинг тикера)
    │
    ├──────────────────┐
    ▼                  ▼
NewsAgent         MarketDataAgent   ← параллельно
    │                  │
    └────────┬──────────┘
             ▼
        AnalysisAgent (LLM)
             │
             ▼
        PortfolioAgent (LLM)
             │
             ▼
        CompileReport → ответ пользователю
```

- **OrchestratorAgent** — маршрутизация запросов, извлечение тикера, компиляция финального отчёта
- **NewsAgent** — сбор и суммаризация финансовых новостей (RSS + LLM)
- **MarketDataAgent** — рыночные данные и технические индикаторы (без LLM — быстро)
- **AnalysisAgent** — технический и фундаментальный анализ (LLM)
- **PortfolioAgent** — рекомендация BUY/HOLD/SELL (LLM)

## Стек технологий

| Компонент | Технология |
|-----------|-----------|
| Язык | Python 3.11+ |
| Агенты | LangGraph |
| LLM | Llama 3.2 1B (Ollama, Metal GPU на macOS) |
| Векторная БД | ChromaDB v2 (RAG-память) |
| Кэш/сессии | Redis 7 |
| UI | Streamlit |
| Контейнеризация | Docker Compose (6 сервисов) |
| Метрики | Prometheus + Grafana |
| Логирование | structlog (JSON) |

## Производительность

| Метрика | Значение |
|---------|---------|
| Время анализа (первый запрос) | ~27 сек |
| Время анализа (кэш Redis) | < 1 сек |
| Ollama (Metal GPU) | в 10–20× быстрее CPU |
| Параллельный сбор данных | News + Market одновременно |

## Быстрый старт

### Требования

- macOS с Apple Silicon (Metal GPU) или Linux с NVIDIA GPU
- Docker Desktop установлен и запущен
- [Ollama](https://ollama.ai/) установлен локально
- Минимум 8 GB RAM, 5 GB свободного места на диске

### Запуск

```bash
# 1. Установить Ollama и скачать модель
brew install ollama
ollama pull llama3.2:1b

# 2. Клонировать репозиторий
git clone <repo-url>
cd dm

# 3. Скопировать конфигурацию
cp .env.example .env

# 4. Запустить все сервисы
docker compose up -d

# 5. Открыть UI
open http://localhost:8501
```

> **Важно**: Ollama запускается локально (не в Docker), чтобы использовать Metal GPU на macOS.
> Контейнер app подключается к Ollama через `host.docker.internal:11434`.

### Локальная разработка (без Docker)

```bash
pip install -r requirements.txt
PYTHONPATH=. OLLAMA_BASE_URL=http://localhost:11434 streamlit run src/app.py
```

## Сервисы

| Сервис | URL | Описание |
|--------|-----|----------|
| FinAgent UI | http://localhost:8501 | Основной интерфейс |
| Grafana | http://localhost:3001 | Дашборды метрик (admin / finagent) |
| Prometheus | http://localhost:9090 | Метрики |
| ChromaDB | http://localhost:8000 | Векторная БД (API v2) |
| Redis | localhost:6379 | Сессии и кэш |

## Структура проекта

```
dm/
├── src/
│   ├── agents/          # Агенты (LangGraph)
│   │   ├── state.py         # AgentState (TypedDict)
│   │   ├── orchestrator.py  # StateGraph + run_analysis()
│   │   ├── news_agent.py    # RSS + LLM суммаризация
│   │   ├── market_agent.py  # yfinance + форматирование (без LLM)
│   │   ├── analysis_agent.py # LLM технический анализ
│   │   └── portfolio_agent.py # LLM рекомендация
│   ├── memory/
│   │   ├── chroma_store.py  # RAG-память (ChromaDB v2)
│   │   └── redis_store.py   # Сессии + кэш (Redis)
│   ├── skills/              # Семантические .md файлы для агентов
│   │   ├── technical_analysis.md
│   │   ├── fundamental_analysis.md
│   │   └── risk_assessment.md
│   ├── prompts/
│   │   └── system_prompts.py  # Системные промпты всех агентов
│   ├── tools/
│   │   ├── market_data.py     # yfinance обёртка (RSI, MACD, BB, SMA)
│   │   ├── news_fetcher.py    # RSS парсер (с User-Agent)
│   │   └── chart_generator.py # Plotly интерактивные графики
│   ├── evals/
│   │   ├── eval_suite.py      # Тесты качества
│   │   └── benchmarks.json    # 9 бенчмарков
│   ├── observability/
│   │   ├── metrics.py         # Prometheus метрики
│   │   └── logging.py         # structlog конфигурация
│   ├── config.py              # Конфигурация (pydantic-settings)
│   └── app.py                 # Streamlit UI с прогресс-баром и кэшем
├── docs/
│   ├── product_vision.md      # Продуктовое видение (13-пунктный canvas)
│   ├── report_urpo.md         # Отчёт УРПО
│   └── report_pi.md           # Отчёт ПИ
├── docker-compose.yml         # 6 сервисов
├── Dockerfile                 # Python 3.11-slim, PYTHONPATH=/app
├── prometheus.yml             # Конфигурация Prometheus
├── requirements.txt           # Python-зависимости
└── .env.example               # Шаблон переменных окружения
```

## Документация

- [Продуктовое видение](docs/product_vision.md)
- [Отчёт УРПО](docs/report_urpo.md)
- [Отчёт ПИ](docs/report_pi.md)
