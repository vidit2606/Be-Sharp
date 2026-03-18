"""Node 2 — retrieve_data: Fetch all raw data and index it into Qdrant."""
from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import tools.edgar_client as edgar
import tools.polygon_client as polygon
import tools.qdrant_client as qdrant
import tools.tavily_client as tavily
from schemas.models import AnalysisState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Transcript retrieval with fallback chain
# ---------------------------------------------------------------------------

def _get_transcript(ticker: str, quarter: str) -> tuple[str, str]:
    """
    Fetch earnings call transcript via Tavily web search.
    Returns (text, source_label).
    """
    text = tavily.search_transcript(ticker, quarter)
    if len(text) > 500:
        return text, "tavily"
    return "", "missing"


# ---------------------------------------------------------------------------
# Financial data retrieval — per-quarter, non-deprecated endpoints
# ---------------------------------------------------------------------------

def _get_financial_data(ticker: str, quarter: str) -> tuple[str, str]:
    """
    Fetch financial filing data for a single quarter using the new (non-deprecated)
    Polygon endpoints, with yfinance and EDGAR as fallbacks.

    Source priority:
      1. Polygon /stocks/financials/v1/income-statements  — actual structured financials
      2. Polygon /benzinga/v1/guidance                    — management guidance (issued at earnings)
      3. Polygon /stocks/filings/vX/index                — full SEC 10-Q/10-K text
      4. yfinance quarterly_financials                   — fallback structured data
      5. EDGAR                                           — fallback full filing text

    Returns (combined_text, source_label).
    """
    combined_parts: list[str] = []
    sources_used: list[str] = []

    # ------------------------------------------------------------------ #
    # 1. Polygon income statements (non-deprecated fundamentals endpoint)
    # ------------------------------------------------------------------ #
    try:
        income_text = polygon.get_income_statements(ticker, quarter)
        if income_text:
            combined_parts.append(income_text)
            sources_used.append("polygon_income_stmt")
            logger.info("      [filing] Polygon income statements: %d chars", len(income_text))
        else:
            logger.info("      [filing] Polygon income statements: no data")
    except Exception as e:
        logger.warning("      [filing] Polygon income statements failed: %s", e)

    # ------------------------------------------------------------------ #
    # 2. Benzinga guidance (management forward-looking statements)
    # ------------------------------------------------------------------ #
    try:
        guidance_text = polygon.get_benzinga_guidance(ticker, quarter)
        if guidance_text:
            combined_parts.append(guidance_text)
            sources_used.append("benzinga_guidance")
            logger.info("      [filing] Benzinga guidance: %d chars", len(guidance_text))
        else:
            logger.info("      [filing] Benzinga guidance: no data")
    except Exception as e:
        logger.warning("      [filing] Benzinga guidance failed: %s", e)

    # ------------------------------------------------------------------ #
    # 3. SEC filing text via Polygon filings index
    # ------------------------------------------------------------------ #
    try:
        sec_text = polygon.get_sec_filing_text(ticker, quarter)
        if sec_text:
            combined_parts.append(sec_text)
            sources_used.append("polygon_sec_filing")
            logger.info("      [filing] Polygon SEC filing text: %d chars", len(sec_text))
        else:
            logger.info("      [filing] Polygon SEC filing: not found")
    except Exception as e:
        logger.warning("      [filing] Polygon SEC filing failed: %s", e)

    combined_text = "\n\n---\n\n".join(combined_parts)

    # ------------------------------------------------------------------ #
    # 4. yfinance fallback (when Polygon sources are thin)
    # ------------------------------------------------------------------ #
    if len(combined_text) < 500:
        try:
            import yfinance as yf
            info = yf.Ticker(ticker)
            qf = info.quarterly_financials
            if qf is not None and not qf.empty:
                yf_text = qf.to_string()
                combined_parts.append(f"=== Quarterly Financials (yfinance) ===\n{yf_text}")
                sources_used.append("yfinance")
                combined_text = "\n\n---\n\n".join(combined_parts)
                logger.info("      [filing] yfinance fallback: %d chars", len(yf_text))
        except Exception as e:
            logger.warning("      [filing] yfinance fallback failed: %s", e)

    # ------------------------------------------------------------------ #
    # 5. EDGAR fallback (full filing text)
    # ------------------------------------------------------------------ #
    if len(combined_text) < 200:
        try:
            edgar_text, edgar_label = edgar.get_filing_for_quarter(ticker, quarter)
            if edgar_text:
                combined_parts.append(f"=== SEC Filing (EDGAR) ===\n{edgar_text}")
                sources_used.append("edgar")
                combined_text = "\n\n---\n\n".join(combined_parts)
                logger.info("      [filing] EDGAR fallback: %d chars", len(edgar_text))
        except Exception as e:
            logger.warning("      [filing] EDGAR fallback failed: %s", e)

    source_label = "+".join(sources_used) if sources_used else "missing"
    return combined_text, source_label


# ---------------------------------------------------------------------------
# Analyst estimates retrieval with 4-source chain
# ---------------------------------------------------------------------------

def _get_analyst_estimates(ticker: str, quarter: str) -> tuple[Dict, str]:
    """
    Fetch analyst estimates via a 4-tier source chain:

    0. Polygon /benzinga/v1/earnings — structured EPS/revenue estimates & actuals
       (precise fiscal quarter/year targeting; also used by analyze_guidance)
    1. Polygon news (Benzinga partnership) — analyst ratings, upgrades/downgrades,
       price target changes around the earnings reporting window.
    2. yfinance — structured consensus estimates (EPS, revenue), recommendation
       distribution, price targets, and upgrade/downgrade history.
    3. Tavily web search — Seeking Alpha, Barron's, MarketBeat, and other financial
       news sites for analyst commentary and consensus coverage.

    All available sources are combined into one rich text block and indexed into Qdrant
    so that analyze_sentiment and analyze_guidance can query the richer data.
    """
    combined_parts: list[str] = []
    sources_used: list[str] = []

    # ------------------------------------------------------------------ #
    # 0. Polygon/Benzinga earnings — structured EPS/revenue estimates
    # ------------------------------------------------------------------ #
    try:
        benzinga_earnings_text = polygon.get_benzinga_earnings(ticker, quarter)
        if benzinga_earnings_text:
            combined_parts.append(benzinga_earnings_text)
            sources_used.append("benzinga_earnings")
            logger.info(
                "      [analyst] Benzinga earnings API: %d chars", len(benzinga_earnings_text)
            )
        else:
            logger.info("      [analyst] Benzinga earnings API: no data found")
    except Exception as e:
        logger.warning("      [analyst] Benzinga earnings API failed: %s", e)

    # ------------------------------------------------------------------ #
    # 1. Polygon.io — Benzinga-sourced analyst ratings / news
    # ------------------------------------------------------------------ #
    try:
        polygon_text = polygon.get_analyst_insights(ticker, quarter)
        if polygon_text:
            combined_parts.append(polygon_text)
            sources_used.append("polygon_benzinga")
            logger.info("      [analyst] Polygon/Benzinga news: %d chars", len(polygon_text))
        else:
            logger.info("      [analyst] Polygon/Benzinga news: no analyst articles found")
    except Exception as e:
        logger.warning("      [analyst] Polygon/Benzinga news failed: %s", e)

    # ------------------------------------------------------------------ #
    # 2. yfinance — structured estimates, recommendations, price targets
    # ------------------------------------------------------------------ #
    try:
        import tools.yfinance_client as yf_client
        yf_text = yf_client.get_analyst_data_text(ticker, quarter)
        if yf_text:
            combined_parts.append(yf_text)
            sources_used.append("yfinance")
            logger.info("      [analyst] yfinance: %d chars", len(yf_text))
        else:
            logger.info("      [analyst] yfinance: no data returned")
    except Exception as e:
        logger.warning("      [analyst] yfinance failed: %s", e)

    # ------------------------------------------------------------------ #
    # 3. Tavily — Seeking Alpha, Barrons, MarketBeat, web search
    # ------------------------------------------------------------------ #
    try:
        tavily_text = tavily.search_analyst_opinions(ticker, quarter)
        if tavily_text:
            combined_parts.append(
                f"=== Analyst Opinions (Web — Seeking Alpha / Barrons / MarketBeat) ===\n{tavily_text}"
            )
            sources_used.append("tavily")
            logger.info("      [analyst] Tavily: %d chars", len(tavily_text))
        else:
            logger.info("      [analyst] Tavily: no results")
    except Exception as e:
        logger.warning("      [analyst] Tavily failed: %s", e)

    if not combined_parts:
        logger.warning("      [analyst] All sources failed for %s %s", ticker, quarter)
        return {}, "missing"

    combined_text = "\n\n---\n\n".join(combined_parts)
    source_label = "+".join(sources_used)
    return {"raw_text": combined_text}, source_label


# ---------------------------------------------------------------------------
# Main retrieval node
# ---------------------------------------------------------------------------

def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    quarters = state["quarters"]

    logger.info("=== NODE 2: retrieve_data ===")
    logger.info("  Ticker: %s | Quarters: %s", ticker, quarters)

    raw_filings: Dict[str, Any] = {}
    raw_transcripts: Dict[str, Optional[str]] = {}
    raw_prices: Dict[str, Any] = {}
    raw_analyst_estimates: Dict[str, Any] = {}
    data_sources: Dict[str, Dict[str, str]] = {}

    for quarter in quarters:
        q_start, q_end = polygon.quarter_to_date_range(quarter)
        parts = quarter.split("_")
        year, q_num = int(parts[1]), int(parts[0].replace("Q", ""))
        data_sources[quarter] = {}

        logger.info("  --- %s ---", quarter)

        # ---- 10-Q / 10-K filing ----
        logger.info("    Fetching financial filing data...")
        filing_text, filing_source = _get_financial_data(ticker, quarter)
        logger.info(
            "    Filing source: %-40s | Text length: %d chars",
            filing_source, len(filing_text),
        )
        raw_filings[quarter] = {"text": filing_text, "financials": None}
        data_sources[quarter]["10-Q"] = filing_source

        # Index filing into Qdrant
        if filing_text:
            try:
                n_chunks = qdrant.index_document(
                    filing_text,
                    ticker=ticker,
                    quarter=quarter,
                    doc_type="10-Q" if q_num != 4 else "10-K",
                    section="financials",
                    date=q_end,
                )
                logger.info("    Indexed filing → %d new Qdrant chunks", n_chunks)
            except Exception as e:
                logger.warning("    Qdrant indexing failed for filing %s: %s", quarter, e)

        # ---- Earnings transcript ----
        logger.info("    Fetching transcript...")
        transcript_text, transcript_source = _get_transcript(ticker, quarter)
        raw_transcripts[quarter] = transcript_text if transcript_text else None
        data_sources[quarter]["transcript"] = transcript_source
        logger.info(
            "    Transcript source: %-20s | Length: %d chars",
            transcript_source, len(transcript_text) if transcript_text else 0,
        )

        # Extract the first source URL embedded by Tavily: "[Source: https://...]"
        if transcript_text:
            url_matches = re.findall(r'\[Source:\s*(https?://[^\]]+)\]', transcript_text)
            if url_matches:
                data_sources[quarter]["transcript_url"] = url_matches[0].strip()
                logger.info("    Transcript URL: %s", data_sources[quarter]["transcript_url"])

        # ---- SEC filing direct URL ----
        try:
            sec_url = polygon.get_sec_filing_url(ticker, quarter)
            if sec_url:
                data_sources[quarter]["sec_filing_url"] = sec_url
                logger.info("    SEC filing URL: %s", sec_url)
        except Exception as e:
            logger.warning("    SEC filing URL lookup failed: %s", e)

        if transcript_text:
            prepared, qa = _split_transcript(transcript_text)
            logger.info(
                "    Transcript split → prepared: %d chars | qa: %d chars",
                len(prepared), len(qa),
            )
            try:
                if prepared:
                    n = qdrant.index_document(prepared, ticker, quarter, "transcript", "prepared_remarks", date=q_end)
                    logger.info("    Indexed prepared_remarks → %d new chunks", n)
                if qa:
                    n = qdrant.index_document(qa, ticker, quarter, "transcript", "qa", date=q_end)
                    logger.info("    Indexed qa → %d new chunks", n)
                if not prepared and not qa:
                    n = qdrant.index_document(transcript_text, ticker, quarter, "transcript", "full", date=q_end)
                    logger.info("    Indexed full transcript → %d new chunks", n)
            except Exception as e:
                logger.warning("    Qdrant indexing failed for transcript %s: %s", quarter, e)

        # ---- Stock OHLCV ----
        window_start = q_start
        window_end = (
            datetime.strptime(q_end, "%Y-%m-%d") + timedelta(days=90)
        ).strftime("%Y-%m-%d")
        ohlcv = polygon.get_ohlcv(ticker, window_start, window_end)
        raw_prices[quarter] = ohlcv
        data_sources[quarter]["prices"] = "polygon" if ohlcv else "missing"
        logger.info(
            "    OHLCV bars: %d (%s to %s)", len(ohlcv) if ohlcv else 0, window_start, window_end
        )

        # ---- Analyst estimates ----
        logger.info("    Fetching analyst estimates...")
        analyst_data, analyst_source = _get_analyst_estimates(ticker, quarter)
        raw_analyst_estimates[quarter] = analyst_data
        data_sources[quarter]["analyst_estimates"] = analyst_source
        logger.info(
            "    Analyst estimates source: %s | Has text: %s",
            analyst_source, bool(analyst_data.get("raw_text")),
        )

        # Note: analyst estimates text is kept in raw_analyst_estimates for guidance scoring
        # but is no longer indexed into Qdrant as analyst_report — sentiment now uses
        # Tavily post-earnings media coverage instead of analyst_report Qdrant chunks.

        # Index earnings news
        earnings_date = polygon.get_earnings_date(ticker, quarter)
        logger.info("    Earnings date: %s", earnings_date or "not found")
        if earnings_date:
            try:
                news_text = tavily.search_earnings_news(ticker, earnings_date)
                if news_text:
                    n = qdrant.index_document(news_text, ticker, quarter, "news", "full", date=earnings_date)
                    data_sources[quarter]["earnings_news"] = "tavily"
                    logger.info("    Indexed earnings news → %d new chunks", n)
            except Exception as e:
                logger.warning("    Qdrant indexing failed for earnings_news %s: %s", quarter, e)

    # ------------------------------------------------------------------ #
    # Extra anchor quarter — one quarter before the oldest in the window.
    # Fetches Benzinga guidance + income statement data ONLY (no transcript,
    # OHLCV, or analyst estimates) so that analyze_guidance can score the
    # oldest quarter in the window against its prior-quarter guidance.
    # ------------------------------------------------------------------ #
    anchor_quarter = _prev_quarter(quarters[-1])
    if anchor_quarter not in raw_filings:
        logger.info("  --- %s (anchor / guidance reference only) ---", anchor_quarter)
        try:
            anchor_text, anchor_source = _get_financial_data(ticker, anchor_quarter)
            raw_filings[anchor_quarter] = {"text": anchor_text, "financials": None}
            data_sources[anchor_quarter] = {
                "10-Q": anchor_source,
                "transcript": "missing",  # not fetched for anchor
            }
            logger.info(
                "  Anchor quarter filing: source=%-30s | %d chars",
                anchor_source, len(anchor_text),
            )
        except Exception as e:
            logger.warning("  Anchor quarter fetch failed for %s: %s", anchor_quarter, e)

    logger.info("  retrieve_data complete. Data sources summary: %s", data_sources)
    return {
        "raw_filings": raw_filings,
        "raw_transcripts": raw_transcripts,
        "raw_prices": raw_prices,
        "raw_analyst_estimates": raw_analyst_estimates,
        "data_sources": data_sources,
        "status_message": "retrieve_data",
    }


def _prev_quarter(quarter: str) -> str:
    """Return the quarter label immediately preceding the given quarter."""
    parts = quarter.split("_")
    q_num = int(parts[0].replace("Q", ""))
    year = int(parts[1])
    if q_num == 1:
        return f"Q4_{year - 1}"
    return f"Q{q_num - 1}_{year}"


def _split_transcript(text: str) -> tuple[str, str]:
    """
    Attempt to split a transcript into prepared remarks and Q&A sections.
    Returns (prepared_remarks, qa_section).
    """
    lower = text.lower()
    qa_markers = [
        "question-and-answer", "question and answer", "q&a session",
        "open the floor to questions", "we will now begin the question",
        "operator:", "we'll now take questions",
    ]
    split_idx = None
    for marker in qa_markers:
        idx = lower.find(marker)
        if idx != -1:
            split_idx = idx
            break

    if split_idx:
        return text[:split_idx].strip(), text[split_idx:].strip()
    return text, ""


if __name__ == "__main__":
    state = {
        "ticker": "AAPL",
        "quarters": ["Q1_2024"],
    }
    result = run(state)
    print("Data sources:", result["data_sources"])
    print("Transcript available:", bool(result["raw_transcripts"].get("Q1_2024")))
