from __future__ import annotations

import feedparser
import httpx
from datetime import datetime
from langchain_core.tools import tool

from src.config import settings

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def _parse_feed(url: str, max_articles: int = 5) -> list[dict]:
    """Parse an RSS feed and return structured articles.

    Uses httpx with a browser User-Agent first so that feeds like Yahoo Finance
    do not block the request, then hands the XML to feedparser.
    """
    try:
        try:
            resp = httpx.get(url, headers=_HEADERS, timeout=10, follow_redirects=True)
            feed = feedparser.parse(resp.text)
        except Exception:
            feed = feedparser.parse(url)
        articles = []
        for entry in feed.entries[:max_articles]:
            published = ""
            if hasattr(entry, "published"):
                published = entry.published
            elif hasattr(entry, "updated"):
                published = entry.updated

            articles.append({
                "title": entry.get("title", "Без заголовка"),
                "link": entry.get("link", ""),
                "published": published,
                "summary": entry.get("summary", "")[:500],
                "source": feed.feed.get("title", "Unknown"),
            })
        return articles
    except Exception:
        return []


@tool
def fetch_financial_news(ticker: str) -> dict:
    """Получить последние финансовые новости по тикеру из RSS-фидов.

    Args:
        ticker: Биржевой тикер (например, AAPL, TSLA)

    Returns:
        Словарь с новостями: заголовок, источник, дата, краткое содержание
    """
    all_articles: list[dict] = []

    for feed_url_template in settings.NEWS_RSS_FEEDS:
        url = feed_url_template.format(ticker=ticker)
        articles = _parse_feed(url, max_articles=settings.MAX_NEWS_ARTICLES)
        all_articles.extend(articles)

    try:
        rss_url = (
            f"https://feeds.finance.yahoo.com/rss/2.0/headline"
            f"?s={ticker}&region=US&lang=en-US"
        )
        yahoo_articles = _parse_feed(rss_url, max_articles=5)
        all_articles.extend(yahoo_articles)
    except Exception:
        pass

    seen_titles: set[str] = set()
    unique_articles: list[dict] = []
    for article in all_articles:
        title = article["title"].lower().strip()
        if title not in seen_titles:
            seen_titles.add(title)
            unique_articles.append(article)

    unique_articles = unique_articles[: settings.MAX_NEWS_ARTICLES]

    return {
        "ticker": ticker.upper(),
        "fetched_at": datetime.now().isoformat(),
        "total_articles": len(unique_articles),
        "articles": unique_articles,
    }


@tool
def fetch_general_market_news() -> dict:
    """Получить общие новости финансовых рынков.

    Returns:
        Словарь с общими рыночными новостями
    """
    general_feeds = [
        "https://feeds.finance.yahoo.com/rss/2.0/headline?s=^GSPC&region=US",
        "https://www.investing.com/rss/news.rss",
    ]

    all_articles: list[dict] = []
    for feed_url in general_feeds:
        articles = _parse_feed(feed_url, max_articles=5)
        all_articles.extend(articles)

    return {
        "topic": "general_market",
        "fetched_at": datetime.now().isoformat(),
        "total_articles": len(all_articles),
        "articles": all_articles[:10],
    }
