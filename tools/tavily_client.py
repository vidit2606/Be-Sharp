"""Tavily search client — primary source for transcripts, news, and analyst opinions."""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import streamlit as st
from tenacity import retry, stop_after_attempt, wait_exponential

try:
    from tavily import TavilyClient as _TavilyClient
    _HAS_TAVILY = True
except ImportError:
    _HAS_TAVILY = False


def _client():
    if not _HAS_TAVILY:
        raise ImportError("tavily-python not installed. Run: pip install tavily-python")
    key = os.environ.get("TAVILY_API_KEY", "")
    if not key:
        raise ValueError("TAVILY_API_KEY environment variable not set")
    return _TavilyClient(api_key=key)


@retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(3))
def _search(query: str, max_results: int = 5, include_raw: bool = True) -> Dict[str, Any]:
    client = _client()
    return client.search(
        query=query,
        search_depth="advanced",
        max_results=max_results,
        include_raw_content=include_raw,
        include_answer=True,
    )


def _extract_text(results: Dict[str, Any]) -> str:
    """Combine answer + raw content from Tavily results into a single string."""
    parts = []
    if results.get("answer"):
        parts.append(results["answer"])
    for r in results.get("results", []):
        raw = r.get("raw_content") or r.get("content") or ""
        if raw:
            parts.append(f"[Source: {r.get('url', '')}]\n{raw[:3000]}")
    return "\n\n---\n\n".join(parts)


@st.cache_data(ttl=3600)
def search_transcript(ticker: str, quarter_label: str) -> str:
    """
    Search for an earnings call transcript for a given ticker and quarter.
    Returns combined raw text or empty string if not found.
    """
    # Parse quarter label
    parts = quarter_label.split("_")
    q_num = parts[0]  # e.g., "Q1"
    year = parts[1]   # e.g., "2024"

    queries = [
        f"{ticker} {q_num} {year} earnings call transcript full",
        f"{ticker} {year} {q_num} earnings conference call transcript",
        f"{ticker} {q_num} {year} quarterly earnings transcript prepared remarks Q&A",
    ]
    for query in queries:
        try:
            results = _search(query, max_results=3)
            text = _extract_text(results)
            if len(text) > 500:
                return text
        except Exception:
            continue
    return ""


@st.cache_data(ttl=3600)
def search_analyst_opinions(ticker: str, quarter_label: str) -> str:
    """
    Search for analyst EPS/revenue estimates around the given quarter.
    Used by guidance scoring only — two focused queries for consensus data.
    """
    parts = quarter_label.split("_")
    q_num = parts[0]
    year = parts[1]

    queries = [
        f"{ticker} {q_num} {year} analyst consensus EPS revenue estimate beat miss",
        f"{ticker} {q_num} {year} earnings estimate guidance forecast wall street",
    ]

    combined = []
    for query in queries:
        try:
            results = _search(query, max_results=3)
            text = _extract_text(results)
            if text:
                combined.append(text)
        except Exception:
            continue

    return "\n\n---\n\n".join(combined)


@st.cache_data(ttl=3600)
def search_earnings_news(ticker: str, earnings_date: str) -> str:
    """Search for news articles around an earnings date (YYYY-MM-DD)."""
    queries = [
        f"{ticker} earnings results {earnings_date} stock reaction",
        f"{ticker} quarterly results stock movement {earnings_date[:7]}",
    ]
    combined = []
    for query in queries:
        try:
            results = _search(query, max_results=3)
            text = _extract_text(results)
            if text:
                combined.append(text)
        except Exception:
            continue
    return "\n\n---\n\n".join(combined)


@st.cache_data(ttl=3600)
def search_outlook(company_name: str, ticker: str, industry: str) -> str:
    """
    Search for current competitive landscape and industry trends.
    Used by generate_outlook node. Cached per session (1 hour TTL).
    """
    import datetime
    current_year = datetime.datetime.now().year

    queries = [
        f"{company_name} {ticker} competitive outlook growth risks {current_year}",
        f"{industry} industry headwinds tailwinds opportunities {current_year}",
    ]
    combined = []
    for query in queries:
        try:
            results = _search(query, max_results=3, include_raw=True)
            text = _extract_text(results)
            if text:
                combined.append(text)
        except Exception:
            continue
    return "\n\n---\n\n".join(combined)



@st.cache_data(ttl=3600)
def search_post_earnings_coverage(
    ticker: str,
    company_name: str,
    earnings_date: str,
    days_after: int = 3,
) -> list:
    """
    Search for post-earnings media coverage from major financial news sources within
    `days_after` days of the earnings date.

    Returns a list of dicts: {title, url, content, published_date}.
    Requires a valid TAVILY_API_KEY.
    """
    from datetime import datetime, timedelta

    try:
        earnings_dt = datetime.strptime(earnings_date, "%Y-%m-%d")
        cutoff_dt = earnings_dt + timedelta(days=days_after)
    except (ValueError, TypeError):
        return []

    earnings_month = earnings_dt.strftime("%B %Y")
    # Use both company name and ticker for best recall
    name_part = company_name if company_name and company_name != ticker else ticker

    queries = [
        f"{name_part} earnings results {earnings_month}",
        f"{ticker} earnings call reaction {earnings_month}",
    ]

    domains = [
        "wsj.com", "ft.com", "cnbc.com", "reuters.com",
        "marketwatch.com", "bloomberg.com",
    ]

    articles: list = []
    for query in queries:
        try:
            client = _client()
            results = client.search(
                query=query,
                search_depth="advanced",
                max_results=5,
                include_raw_content=True,
                include_answer=False,
                include_domains=domains,
            )
            for r in results.get("results", []):
                pub_str = r.get("published_date") or ""
                pub_dt = None
                for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
                    try:
                        pub_dt = datetime.strptime(pub_str[:len(fmt)], fmt)
                        break
                    except (ValueError, TypeError):
                        continue
                # Include if within window OR date unknown (can't filter)
                if pub_dt is None or (earnings_dt <= pub_dt <= cutoff_dt):
                    articles.append({
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "content": (r.get("raw_content") or r.get("content") or "")[:2000],
                        "published_date": pub_str,
                    })
        except Exception:
            continue

    # Deduplicate by URL
    seen: set = set()
    unique = []
    for a in articles:
        if a["url"] not in seen:
            seen.add(a["url"])
            unique.append(a)
    return unique


if __name__ == "__main__":
    text = search_transcript("AAPL", "Q1_2024")
    print("Transcript snippet:", text[:500] if text else "Not found")
