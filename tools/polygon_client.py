"""Polygon.io API client with caching and retry logic."""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import requests
import streamlit as st
from tenacity import retry, stop_after_attempt, wait_exponential

POLYGON_BASE = "https://api.polygon.io"
logger = logging.getLogger(__name__)


def _api_key() -> str:
    key = os.environ.get("POLYGON_API_KEY", "")
    if not key:
        raise ValueError("POLYGON_API_KEY environment variable not set")
    return key


@retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(3))
def _get(endpoint: str, params: Optional[Dict] = None) -> Dict:
    p = params or {}
    p["apiKey"] = _api_key()
    resp = requests.get(f"{POLYGON_BASE}{endpoint}", params=p, timeout=30)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Company info
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_company_info(ticker: str) -> Dict[str, Any]:
    """Return reference info for a ticker (name, sector, description, exchange)."""
    try:
        data = _get(f"/v3/reference/tickers/{ticker.upper()}")
        r = data.get("results", {})
        return {
            "name": r.get("name", ticker),
            "sector": r.get("sic_description", "N/A"),
            "exchange": r.get("primary_exchange", "N/A"),
            "description": r.get("description", "No description available."),
            "homepage": r.get("homepage_url", ""),
            "market_cap": r.get("market_cap"),
        }
    except Exception:
        return {"name": ticker, "sector": "N/A", "exchange": "N/A", "description": "N/A"}


# ---------------------------------------------------------------------------
# OHLCV price data
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_ohlcv(
    ticker: str,
    from_date: str,
    to_date: str,
    timespan: str = "day",
    multiplier: int = 1,
) -> List[Dict[str, Any]]:
    """Return OHLCV bars for ticker between from_date and to_date (YYYY-MM-DD)."""
    try:
        data = _get(
            f"/v2/aggs/ticker/{ticker.upper()}/range/{multiplier}/{timespan}/{from_date}/{to_date}",
            params={"adjusted": "true", "sort": "asc", "limit": 5000},
        )
        return data.get("results", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Income statements — /stocks/financials/v1/income-statements
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_income_statements(ticker: str, quarter_label: str) -> str:
    """
    Fetch actual quarterly income statement data from
    /stocks/financials/v1/income-statements (non-deprecated).

    Uses fiscal_year + fiscal_quarter for precise targeting.

    Returns a formatted text block for LLM ingestion, or "" on failure.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)

    try:
        data = _get(
            "/stocks/financials/v1/income-statements",
            params={
                "tickers": ticker.upper(),
                "fiscal_year": year,
                "fiscal_quarter": q,
                "timeframe": "quarterly",
                "limit": 5,
                "sort": "period_end.desc",
            },
        )
        results = data.get("results", [])
        if not results:
            logger.debug("get_income_statements: no results for %s %s", ticker, quarter_label)
            return ""

        parts = [f"=== Income Statement — {ticker} {quarter_label} (Polygon Fundamentals) ==="]

        for entry in results[:2]:
            period_end = entry.get("period_end", "")
            filing_date = entry.get("filing_date", "")
            fy = entry.get("fiscal_year", "")
            fq = entry.get("fiscal_quarter", "")
            if period_end:
                parts.append(f"Period End: {period_end} | Filed: {filing_date} | FY{fy} Q{fq}")

            lines = ["--- Income Statement ---"]

            def _fmt(val: Any, label: str) -> Optional[str]:
                if val is None:
                    return None
                try:
                    v = float(val)
                    if abs(v) >= 1e9:
                        return f"  {label}: ${v / 1e9:.2f}B"
                    elif abs(v) >= 1e6:
                        return f"  {label}: ${v / 1e6:.2f}M"
                    else:
                        return f"  {label}: {v:.4f}"
                except (TypeError, ValueError):
                    return f"  {label}: {val}"

            field_labels = [
                ("revenue", "Revenue"),
                ("gross_profit", "Gross Profit"),
                ("operating_income", "Operating Income"),
                ("ebitda", "EBITDA"),
                ("consolidated_net_income_loss", "Net Income (Consolidated)"),
                ("net_income_loss_attributable_common_shareholders", "Net Income (to Common)"),
                ("basic_earnings_per_share", "EPS (Basic)"),
                ("diluted_earnings_per_share", "EPS (Diluted)"),
                ("basic_shares_outstanding", "Shares Outstanding (Basic)"),
                ("diluted_shares_outstanding", "Shares Outstanding (Diluted)"),
                ("cost_of_revenue", "Cost of Revenue"),
                ("research_development", "R&D"),
                ("selling_general_administrative", "SG&A"),
                ("total_operating_expenses", "Total Operating Expenses"),
                ("interest_expense", "Interest Expense"),
                ("income_taxes", "Income Taxes"),
            ]
            for field, label in field_labels:
                line = _fmt(entry.get(field), label)
                if line:
                    lines.append(line)

            if len(lines) > 1:
                parts.append("\n".join(lines))

        return "\n\n".join(parts) if len(parts) > 1 else ""

    except Exception as e:
        logger.warning("get_income_statements failed for %s %s: %s", ticker, quarter_label, e)
        return ""


# ---------------------------------------------------------------------------
# SEC filings — /stocks/filings/vX/index
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_sec_filing_text(ticker: str, quarter_label: str) -> str:
    """
    Locate a 10-Q or 10-K filing via /stocks/filings/vX/index and fetch its text.

    Searches for filings filed after the quarter end date, fetches the filing_url
    from the first result, and returns up to ~10,000 chars of text content.

    Returns a formatted text block or "" on failure.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    form_type = "10-K" if q == 4 else "10-Q"

    # Filings are usually submitted 4–12 weeks after quarter end
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=120)).strftime("%Y-%m-%d")

    try:
        data = _get(
            "/stocks/filings/vX/index",
            params={
                "ticker": ticker.upper(),
                "form_type": form_type,
                "filing_date.gte": q_end,
                "filing_date.lte": search_end,
                "sort": "filing_date.asc",
                "limit": 5,
            },
        )
        results = data.get("results", [])
        if not results:
            logger.debug("get_sec_filing_text: no %s found for %s %s", form_type, ticker, quarter_label)
            return ""

        filing = results[0]
        filed_at = (filing.get("filing_date") or "")[:10]
        filing_url = filing.get("filing_url", "")
        accession = filing.get("accession_number", "")

        logger.info(
            "  SEC %s filing found: %s %s accession=%s filed=%s",
            form_type, ticker, quarter_label, accession, filed_at,
        )

        if not filing_url:
            logger.debug("get_sec_filing_text: no filing_url in result")
            return ""

        text_content = _fetch_filing_document(filing_url)
        if not text_content:
            return ""

        header = (
            f"=== {form_type} SEC Filing — {ticker} {quarter_label} "
            f"(accession {accession}, filed {filed_at}) ==="
        )
        return f"{header}\n\n{text_content[:10000]}"

    except Exception as e:
        logger.warning("get_sec_filing_text failed for %s %s: %s", ticker, quarter_label, e)
        return ""


@st.cache_data(ttl=3600)
def get_sec_filing_url(ticker: str, quarter_label: str) -> str:
    """
    Return the direct EDGAR filing URL (actual document) for a given quarter's 10-Q or 10-K.
    This is the same Polygon filings index call as get_sec_filing_text(), but returns only
    the filing_url so the UI can link users directly to the SEC document.

    Returns "" if not found.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    form_type = "10-K" if q == 4 else "10-Q"
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=120)).strftime("%Y-%m-%d")

    try:
        data = _get(
            "/stocks/filings/vX/index",
            params={
                "ticker": ticker.upper(),
                "form_type": form_type,
                "filing_date.gte": q_end,
                "filing_date.lte": search_end,
                "sort": "filing_date.asc",
                "limit": 1,
            },
        )
        results = data.get("results", [])
        if not results:
            return ""

        filing = results[0]
        accession = filing.get("accession_number", "")  # e.g. "0000320193-25-000057"
        filing_url = filing.get("filing_url", "")       # e.g. ".../320193/0000320193-25-000057.txt"

        # Build the EDGAR filing INDEX page URL — more user-friendly than the raw .txt.
        # Index URL pattern: /Archives/edgar/data/{CIK}/{accession_nodashes}/{accession}-index.htm
        if accession and filing_url:
            try:
                # Extract CIK from the filing_url path segment
                # e.g. https://www.sec.gov/Archives/edgar/data/320193/0000320193-25-000057.txt
                import re as _re
                cik_match = _re.search(r'/edgar/data/(\d+)/', filing_url)
                if cik_match:
                    cik = cik_match.group(1)
                    acc_nodashes = accession.replace("-", "")
                    return (
                        f"https://www.sec.gov/Archives/edgar/data/{cik}"
                        f"/{acc_nodashes}/{accession}-index.htm"
                    )
            except Exception:
                pass

        return filing_url  # fall back to raw .txt if parsing fails
    except Exception as e:
        logger.warning("get_sec_filing_url failed for %s %s: %s", ticker, quarter_label, e)
        return ""


def _fetch_filing_document(url: str) -> str:
    """
    Fetch a filing document from a URL. Handles JSON, HTML, and plain text.
    Strips HTML tags when content is HTML. Returns up to 15,000 chars or "" on failure.
    Not cached — intended to be called only from cached wrappers.
    """
    try:
        resp = requests.get(
            url,
            timeout=30,
            headers={"User-Agent": "CredibilityAnalyzer/1.0 research@example.com"},
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()

        if "json" in content_type or url.lower().endswith(".json"):
            data = resp.json()
            # EDGAR JSON filings may nest text in 'body', 'text', or other keys
            text = data.get("body") or data.get("text") or ""
            if not text:
                # Flatten all string values recursively
                def _flatten(obj: Any, depth: int = 0) -> str:
                    if depth > 4:
                        return ""
                    if isinstance(obj, str):
                        return obj
                    if isinstance(obj, dict):
                        return " ".join(_flatten(v, depth + 1) for v in obj.values())
                    if isinstance(obj, list):
                        return " ".join(_flatten(i, depth + 1) for i in obj)
                    return str(obj)
                text = _flatten(data)
            return text[:15000]

        elif "html" in content_type or url.lower().endswith((".htm", ".html")):
            from html.parser import HTMLParser

            class _TextExtractor(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.text_parts: List[str] = []
                    self._skip = False

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style", "head"):
                        self._skip = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style", "head"):
                        self._skip = False

                def handle_data(self, data):
                    if not self._skip:
                        stripped = data.strip()
                        if stripped:
                            self.text_parts.append(stripped)

            extractor = _TextExtractor()
            extractor.feed(resp.text)
            return " ".join(extractor.text_parts)[:15000]

        else:
            # Plain text or unknown — return as-is
            return resp.text[:15000]

    except Exception as e:
        logger.warning("_fetch_filing_document failed for %s: %s", url, e)
        return ""


# ---------------------------------------------------------------------------
# Benzinga earnings estimates — /benzinga/v1/earnings
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_benzinga_earnings(ticker: str, quarter_label: str) -> str:
    """
    Fetch structured analyst EPS/revenue estimates (and actuals when available) from
    /benzinga/v1/earnings.

    Filters by fiscal_year + fiscal_period for precise quarter targeting.
    Returns both the consensus estimate and the actual reported figures
    (eps_surprise_percent, revenue_surprise_percent included when present).

    Returns a formatted text block or "" if no data is available.
    """
    year, q = _parse_quarter_label(quarter_label)
    q_start, q_end = _quarter_date_range(year, q)
    # Earnings are typically released 4–10 weeks after quarter end
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=90)).strftime("%Y-%m-%d")

    try:
        data = _get(
            "/benzinga/v1/earnings",
            params={
                "ticker": ticker.upper(),
                "fiscal_year": year,
                "fiscal_period": f"Q{q}",
                "date.gte": q_start,
                "date.lte": search_end,
                "sort": "date.desc",
                "limit": 10,
            },
        )
        results = data.get("results", [])
        if not results:
            logger.debug("get_benzinga_earnings: no results for %s %s", ticker, quarter_label)
            return ""

        parts = [
            f"=== Benzinga Earnings Estimates & Actuals — {ticker} {quarter_label} ==="
        ]

        for r in results[:5]:
            lines = []
            date = (r.get("date") or "")[:10]
            fiscal_period = r.get("fiscal_period", "")
            fiscal_year = r.get("fiscal_year", "")
            date_status = r.get("date_status", "")
            importance = r.get("importance")

            if date:
                status_str = f" ({date_status})" if date_status else ""
                lines.append(f"Earnings Date: {date}{status_str}")
            if fiscal_period and fiscal_year:
                lines.append(f"Fiscal Period: {fiscal_period} {fiscal_year}")

            # --- EPS ---
            est_eps = r.get("estimated_eps")
            act_eps = r.get("actual_eps")
            prev_eps = r.get("previous_eps")
            eps_surprise = r.get("eps_surprise")
            eps_surprise_pct = r.get("eps_surprise_percent")
            eps_method = r.get("eps_method", "")

            if est_eps is not None:
                lines.append(
                    f"EPS Estimate: ${est_eps:.4f}"
                    + (f" ({eps_method})" if eps_method else "")
                )
            if act_eps is not None:
                lines.append(f"EPS Actual: ${act_eps:.4f}")
            if eps_surprise is not None:
                lines.append(f"EPS Surprise: {eps_surprise:+.4f}")
            if eps_surprise_pct is not None:
                lines.append(f"EPS Surprise %: {eps_surprise_pct:+.2f}%")
            if prev_eps is not None:
                lines.append(f"EPS Prior Period: ${prev_eps:.4f}")

            # --- Revenue ---
            est_rev = r.get("estimated_revenue")
            act_rev = r.get("actual_revenue")
            prev_rev = r.get("previous_revenue")
            rev_surprise = r.get("revenue_surprise")
            rev_surprise_pct = r.get("revenue_surprise_percent")
            rev_method = r.get("revenue_method", "")

            def _fmt_rev(v: Any) -> str:
                try:
                    fv = float(v)
                    if abs(fv) >= 1e9:
                        return f"${fv / 1e9:.2f}B"
                    elif abs(fv) >= 1e6:
                        return f"${fv / 1e6:.2f}M"
                    return str(v)
                except (TypeError, ValueError):
                    return str(v)

            if est_rev is not None:
                lines.append(
                    f"Revenue Estimate: {_fmt_rev(est_rev)}"
                    + (f" ({rev_method})" if rev_method else "")
                )
            if act_rev is not None:
                lines.append(f"Revenue Actual: {_fmt_rev(act_rev)}")
            if rev_surprise is not None:
                lines.append(f"Revenue Surprise: {_fmt_rev(rev_surprise)}")
            if rev_surprise_pct is not None:
                lines.append(f"Revenue Surprise %: {rev_surprise_pct:+.2f}%")
            if prev_rev is not None:
                lines.append(f"Revenue Prior Period: {_fmt_rev(prev_rev)}")

            notes = r.get("notes", "")
            if notes:
                lines.append(f"Notes: {notes[:400]}")

            if len(lines) > 1:
                parts.append("\n".join(lines))

        return "\n\n---\n\n".join(parts) if len(parts) > 1 else ""

    except Exception as e:
        logger.warning("get_benzinga_earnings failed for %s %s: %s", ticker, quarter_label, e)
        return ""


# ---------------------------------------------------------------------------
# Benzinga guidance — /benzinga/v1/guidance
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_benzinga_guidance(ticker: str, quarter_label: str) -> str:
    """
    Fetch management forward-looking guidance from /benzinga/v1/guidance.

    Management typically issues guidance for the NEXT quarter at earnings time
    (4–8 weeks after the current quarter end). Captures EPS and revenue guidance
    ranges and any notes.

    Returns a formatted text block or "" on failure.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    # Guidance is issued around earnings reporting time — within 60 days after quarter end
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=60)).strftime("%Y-%m-%d")

    try:
        data = _get(
            "/benzinga/v1/guidance",
            params={
                "ticker": ticker.upper(),
                "date.gte": q_end,
                "date.lte": search_end,
                "sort": "date.desc",
                "limit": 10,
            },
        )
        results = data.get("results", [])
        if not results:
            logger.debug("get_benzinga_guidance: no results for %s %s", ticker, quarter_label)
            return ""

        parts = [
            f"=== Management Guidance — {ticker} {quarter_label} (Polygon/Benzinga) ==="
        ]

        for r in results[:5]:
            lines = []
            date = (r.get("date") or "")[:10]
            fiscal_period = r.get("fiscal_period", "")
            fiscal_year = r.get("fiscal_year", "")
            release_type = r.get("release_type", "")
            currency = r.get("currency", "USD")
            eps_method = r.get("eps_method", "")
            rev_method = r.get("revenue_method", "")

            if date:
                type_str = f" ({release_type})" if release_type else ""
                lines.append(f"Guidance Date: {date}{type_str}")
            if fiscal_period and fiscal_year:
                lines.append(f"For Period: {fiscal_period} {fiscal_year}")

            # --- EPS Guidance ---
            est_eps = r.get("estimated_eps_guidance")
            min_eps = r.get("min_eps_guidance")
            max_eps = r.get("max_eps_guidance")
            prev_min_eps = r.get("previous_min_eps_guidance")
            prev_max_eps = r.get("previous_max_eps_guidance")

            method_str = f" ({eps_method})" if eps_method else ""
            if est_eps is not None:
                lines.append(f"EPS Guidance (mid): ${est_eps:.4f}{method_str}")
            if min_eps is not None and max_eps is not None:
                lines.append(f"EPS Guidance Range: ${min_eps:.4f} – ${max_eps:.4f}{method_str}")
            elif min_eps is not None:
                lines.append(f"EPS Guidance Low: ${min_eps:.4f}{method_str}")
            elif max_eps is not None:
                lines.append(f"EPS Guidance High: ${max_eps:.4f}{method_str}")
            if prev_min_eps is not None and prev_max_eps is not None:
                lines.append(f"Prior EPS Guidance: ${prev_min_eps:.4f} – ${prev_max_eps:.4f}")

            # --- Revenue Guidance ---
            est_rev = r.get("estimated_revenue_guidance")
            min_rev = r.get("min_revenue_guidance")
            max_rev = r.get("max_revenue_guidance")
            prev_min_rev = r.get("previous_min_revenue_guidance")
            prev_max_rev = r.get("previous_max_revenue_guidance")

            def _fmt_rev(v: Any) -> str:
                try:
                    fv = float(v)
                    if abs(fv) >= 1e9:
                        return f"${fv / 1e9:.2f}B"
                    elif abs(fv) >= 1e6:
                        return f"${fv / 1e6:.2f}M"
                    return str(v)
                except (TypeError, ValueError):
                    return str(v)

            rev_method_str = f" ({rev_method})" if rev_method else ""
            if est_rev is not None:
                lines.append(f"Revenue Guidance (mid): {_fmt_rev(est_rev)}{rev_method_str}")
            if min_rev is not None and max_rev is not None:
                lines.append(
                    f"Revenue Guidance Range: {_fmt_rev(min_rev)} – {_fmt_rev(max_rev)}{rev_method_str}"
                )
            elif min_rev is not None:
                lines.append(f"Revenue Guidance Low: {_fmt_rev(min_rev)}{rev_method_str}")
            elif max_rev is not None:
                lines.append(f"Revenue Guidance High: {_fmt_rev(max_rev)}{rev_method_str}")
            if prev_min_rev is not None and prev_max_rev is not None:
                lines.append(
                    f"Prior Revenue Guidance: {_fmt_rev(prev_min_rev)} – {_fmt_rev(prev_max_rev)}"
                )

            notes = r.get("notes", "")
            if notes:
                lines.append(f"Notes: {notes[:500]}")

            if len(lines) > 1:
                parts.append("\n".join(lines))

        return "\n\n---\n\n".join(parts) if len(parts) > 1 else ""

    except Exception as e:
        logger.warning("get_benzinga_guidance failed for %s %s: %s", ticker, quarter_label, e)
        return ""


# ---------------------------------------------------------------------------
# News feed and analyst insights (Benzinga news partnership)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_news(ticker: str, from_date: str, to_date: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Return news articles for a ticker in a date window."""
    try:
        data = _get(
            "/v2/reference/news",
            params={
                "ticker": ticker.upper(),
                "published_utc.gte": from_date,
                "published_utc.lte": to_date,
                "order": "desc",
                "limit": limit,
            },
        )
        return data.get("results", [])
    except Exception:
        return []


@st.cache_data(ttl=3600)
def get_analyst_insights(ticker: str, quarter_label: str) -> str:
    """
    Fetch analyst-related content from Polygon's news feed (Benzinga partnership).
    Covers analyst ratings, upgrades/downgrades, and price target changes around
    the earnings reporting window for the given quarter.

    Returns a formatted text block for LLM ingestion, or "" if nothing found.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    # Analyst activity typically clusters within 60 days after quarter end
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=60)).strftime("%Y-%m-%d")

    articles = get_news(ticker, q_end, search_end, limit=50)

    analyst_keywords = {
        "upgrade", "downgrade", "price target", "analyst", "rating",
        "outperform", "underperform", "buy", "sell", "neutral",
        "overweight", "underweight", "initiated", "reiterate", "coverage",
        "consensus", "estimate", "forecast", "eps", "revenue estimate",
    }

    analyst_articles = []
    for article in articles:
        title = (article.get("title") or "").lower()
        desc = (article.get("description") or "").lower()
        combined = title + " " + desc
        if any(kw in combined for kw in analyst_keywords):
            analyst_articles.append(article)

    if not analyst_articles:
        return ""

    parts = [
        f"=== Analyst Ratings & Price Targets — {ticker} {quarter_label} (Polygon/Benzinga News) ==="
    ]
    for a in analyst_articles[:15]:
        pub_date = (a.get("published_utc") or "")[:10]
        publisher = (a.get("publisher") or {}).get("name", "Unknown")
        title = a.get("title", "")
        desc = a.get("description", "")
        line = f"[{pub_date}] [{publisher}] {title}"
        if desc and desc.lower().strip() != title.lower().strip():
            line += f"\n  {desc[:300]}"
        parts.append(line)

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Earnings date detection
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_earnings_date(ticker: str, quarter_label: str) -> Optional[str]:
    """
    Attempt to find the earnings release date for a given quarter.

    First tries /benzinga/v1/earnings with the confirmed date_status filter.
    Falls back to scanning Polygon news headlines for earnings keywords.
    Returns ISO date string (YYYY-MM-DD) or a 6-week fallback estimate.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    search_end = (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=90)).strftime("%Y-%m-%d")

    # 1. Try Benzinga earnings endpoint for confirmed date
    try:
        data = _get(
            "/benzinga/v1/earnings",
            params={
                "ticker": ticker.upper(),
                "fiscal_year": year,
                "fiscal_period": f"Q{q}",
                "date.gte": q_end,
                "date.lte": search_end,
                "sort": "date.asc",
                "limit": 5,
            },
        )
        for r in data.get("results", []):
            date = (r.get("date") or "")[:10]
            if date:
                logger.debug("get_earnings_date: found via benzinga earnings: %s", date)
                return date
    except Exception:
        pass

    # 2. Fallback: scan news headlines
    articles = get_news(ticker, q_end, search_end, limit=50)
    keywords = ["earnings", "quarterly results", f"q{q}", "eps"]
    for article in articles:
        title = (article.get("title") or "").lower()
        if any(k in title for k in keywords):
            pub = article.get("published_utc", "")
            if pub:
                return pub[:10]

    # 3. Final fallback: 6 weeks after quarter end
    return (datetime.strptime(q_end, "%Y-%m-%d") + timedelta(weeks=6)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Deprecated — kept for backward compatibility
# ---------------------------------------------------------------------------

@st.cache_data(ttl=3600)
def get_financials(ticker: str, limit: int = 16) -> List[Dict[str, Any]]:
    """
    [DEPRECATED] Return quarterly financial statements from Polygon's v3 endpoint.
    Polygon's /v3/reference/financials is deprecated.
    Use get_income_statements() for current access.
    Retained for backward compatibility only.
    """
    try:
        data = _get(
            "/v3/reference/financials",
            params={
                "ticker": ticker.upper(),
                "timeframe": "quarterly",
                "order": "desc",
                "limit": limit,
            },
        )
        return data.get("results", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Quarter helpers (used internally and by retrieve_data)
# ---------------------------------------------------------------------------

def _parse_quarter_label(label: str):
    """Parse 'Q1_2024' -> (2024, 1)."""
    parts = label.split("_")
    q = int(parts[0].replace("Q", ""))
    year = int(parts[1])
    return year, q


def _quarter_date_range(year: int, q: int):
    """Return (start_date, end_date) ISO strings for a calendar quarter."""
    starts = {1: f"{year}-01-01", 2: f"{year}-04-01", 3: f"{year}-07-01", 4: f"{year}-10-01"}
    ends = {1: f"{year}-03-31", 2: f"{year}-06-30", 3: f"{year}-09-30", 4: f"{year}-12-31"}
    return starts[q], ends[q]


def quarter_to_date_range(quarter_label: str):
    year, q = _parse_quarter_label(quarter_label)
    return _quarter_date_range(year, q)


def extract_financials_for_quarter(financials: List[Dict], quarter_label: str) -> Optional[Dict]:
    """
    [DEPRECATED helper] Find the Polygon v3 financials entry closest to a given quarter label.
    Superseded by get_income_statements(). Retained for backward compatibility.
    """
    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)
    for entry in financials:
        period_end = entry.get("end_date", "")
        if period_end and period_end <= q_end:
            return entry
    return None


if __name__ == "__main__":
    import json
    print("Company info:", json.dumps(get_company_info("AAPL"), indent=2))
    print("OHLCV (3 bars):", get_ohlcv("AAPL", "2024-01-02", "2024-01-05")[:3])
    print("Income statements:", get_income_statements("AAPL", "Q1_2024")[:500])
    print("Benzinga earnings:", get_benzinga_earnings("AAPL", "Q1_2024")[:500])
    print("Benzinga guidance:", get_benzinga_guidance("AAPL", "Q1_2024")[:500])
