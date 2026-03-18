"""Node 7 — analyze_sentiment: LLM-based sentiment scoring (runs parallel to node 6).

Management sentiment is scored from earnings call prepared remarks (Qdrant).
Market/media sentiment is scored from post-earnings coverage scraped live via Tavily
(WSJ, FT, CNBC, Reuters, MarketWatch) within a 3-day window after the earnings date.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import tools.polygon_client as polygon
import tools.qdrant_client as qdrant
import tools.tavily_client as tavily
from schemas.models import AnalysisState, SentimentAnalysis

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")


class _SentimentAnalysisOutput(BaseModel):
    management_sentiment: float = Field(description="Management tone score -1 to 1")
    market_sentiment: float = Field(
        description="Aggregate tone of post-earnings media coverage -1 to 1"
    )
    gap: float = Field(description="management_sentiment minus market_sentiment")
    reasoning: str = Field(
        description="One paragraph explaining the sentiment gap and what it signals for investors going forward"
    )
    management_summary: List[str] = Field(
        default_factory=list,
        description=(
            "3-5 Axios-style bullets summarizing management's key themes and tone. "
            "Format each bullet: '**Bold lead sentence stating the key point.** One follow-up sentence with specific detail.'"
        ),
    )
    media_summary: List[str] = Field(
        default_factory=list,
        description=(
            "3-5 Axios-style bullets on how media/market received the earnings. "
            "Format: '**Bold lead sentence.** Detail. [(domain.com)](full-url)' — "
            "append markdown URL link when referencing a specific article. Omit link if no URL available."
        ),
    )
    management_excerpts: List[str] = Field(default_factory=list)
    media_excerpts: List[str] = Field(default_factory=list)


llm_sentiment = llm.with_structured_output(_SentimentAnalysisOutput)

SYSTEM_PROMPT = """You are a financial sentiment analyst writing for retail investors who want to quickly understand earnings coverage.

MANAGEMENT SENTIMENT: Score the prepared remarks tone from -1.0 (very pessimistic) to +1.0 (very optimistic).

MARKET/MEDIA SENTIMENT: Score the post-earnings media coverage from -1.0 (negative reception) to +1.0 (positive reception).
  - Negative: missed estimates, disappointing guidance, analyst downgrades, skeptical coverage
  - Positive: beat estimates, strong guidance, analyst upgrades, celebratory coverage

GAP = management_sentiment − market_sentiment
  - Positive gap → management more bullish than coverage (watch for overconfidence)
  - Negative gap → management more conservative than coverage (potential upside)

MANAGEMENT SUMMARY: Write 3-5 Axios-style bullets on what management emphasized and their confidence level.
  Format each bullet: "**Bold lead (key point in plain English).** One follow-up sentence with specific detail."
  Focus on: what they were confident about, what they downplayed, any surprising admissions or pivots.

MEDIA SUMMARY: Write 3-5 Axios-style bullets on how media and analysts received the results.
  Format: "**Bold lead sentence.** Detail sentence. [(domain.com)](full-url)"
  Include the article URL in markdown format when you reference a specific piece of coverage.
  If no URL is available for a claim, omit the link.
  Focus on: beat/miss reaction, guidance reception, key concerns or praise, analyst sentiment shifts.

REASONING: One paragraph explaining the gap and what it means for investors going forward.

EXCERPTS: Include 2-3 direct quotes that best illustrate each sentiment score.
IMPORTANT: Only use text from the provided content. Do NOT fabricate numbers, quotes, or URLs.
If content is insufficient, set scores to 0.0 and explain in reasoning."""

USER_PROMPT = """MANAGEMENT PREPARED REMARKS:
{mgmt_context}

POST-EARNINGS MEDIA COVERAGE (WSJ, FT, CNBC, Reuters, MarketWatch):
{media_context}

Quarter: {quarter}
Earnings date: {earnings_date}

Score management sentiment from the prepared remarks and market/media sentiment from the coverage.
Write Axios-style summaries for each. Calculate the gap."""


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    company_name = state.get("company_name", ticker)
    quarters = state["quarters"]
    data_sources = {q: dict(v) for q, v in (state.get("data_sources") or {}).items()}

    logger.info("=== NODE 7: analyze_sentiment ===")
    sentiment_analyses: List[SentimentAnalysis] = []

    for quarter in quarters:
        logger.info("  Scoring sentiment for %s", quarter)
        transcript_missing = data_sources.get(quarter, {}).get("transcript") == "missing"

        # ------------------------------------------------------------------ #
        # 1. Management prepared remarks (from Qdrant transcript index)
        # ------------------------------------------------------------------ #
        mgmt_chunks = qdrant.similarity_search(
            "outlook revenue growth profitability strategy performance",
            ticker=ticker,
            quarter=quarter,
            doc_type="transcript",
            section="prepared_remarks",
            k=6,
        )

        # ------------------------------------------------------------------ #
        # 2. Post-earnings media coverage (Tavily live search, 3-day window)
        # ------------------------------------------------------------------ #
        earnings_date = polygon.get_earnings_date(ticker, quarter)
        media_articles: list = []
        if earnings_date:
            try:
                media_articles = tavily.search_post_earnings_coverage(
                    ticker=ticker,
                    company_name=company_name,
                    earnings_date=earnings_date,
                    days_after=3,
                )
            except Exception as e:
                logger.warning("    Tavily post-earnings search failed: %s", e)

        logger.info(
            "    Sources → mgmt_chunks: %d | media_articles: %d | earnings_date: %s",
            len(mgmt_chunks), len(media_articles), earnings_date or "not found",
        )

        # If neither source has content, record as unavailable
        if transcript_missing and not media_articles:
            logger.warning("    → No transcript or media data — skipping")
            sentiment_analyses.append(
                SentimentAnalysis(
                    quarter=quarter,
                    management_sentiment=None,
                    market_sentiment=None,
                    gap=None,
                    reasoning="Transcript and post-earnings media data unavailable — sentiment cannot be assessed.",
                    source_excerpts=[],
                    media_sources_found=[],
                )
            )
            continue

        mgmt_context = "\n\n".join(filter(None, mgmt_chunks)) or "No management remarks available."

        # Build media context text from article snippets
        media_parts = []
        media_source_urls = []
        for art in media_articles[:5]:
            if art.get("content"):
                source_label = art.get("url") or art.get("title") or "Unknown source"
                media_parts.append(f"[{source_label}]\n{art['content'][:800]}")
                if art.get("url"):
                    media_source_urls.append(art["url"])
        media_context = "\n\n---\n\n".join(media_parts) or "No post-earnings media coverage found."

        logger.info("    Calling GPT-4o-mini for sentiment scoring...")
        try:
            result = llm_sentiment.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=USER_PROMPT.format(
                    mgmt_context=mgmt_context[:3000],
                    media_context=media_context[:3000],
                    quarter=quarter,
                    earnings_date=earnings_date or "Unknown",
                )),
            ])
            logger.info(
                "    → Mgmt sentiment: %+.3f | Market: %+.3f | Gap: %+.3f",
                result.management_sentiment, result.market_sentiment, result.gap,
            )
            mgmt_exc = result.management_excerpts[:3]
            media_exc = result.media_excerpts[:3]
            # Enforce signed gap: management - market
            signed_gap = round(result.management_sentiment - result.market_sentiment, 3)
            sentiment_analyses.append(
                SentimentAnalysis(
                    quarter=quarter,
                    management_sentiment=round(result.management_sentiment, 3),
                    market_sentiment=round(result.market_sentiment, 3),
                    gap=signed_gap,
                    reasoning=result.reasoning,
                    source_excerpts=mgmt_exc + media_exc,
                    management_excerpts=mgmt_exc,
                    media_excerpts=media_exc,
                    media_sources_found=media_source_urls,
                    management_summary=result.management_summary,
                    media_summary=result.media_summary,
                )
            )
            # Store up to 3 article URLs in data_sources for this quarter
            if quarter not in data_sources:
                data_sources[quarter] = {}
            data_sources[quarter]["sentiment_article_urls"] = media_source_urls[:3]
        except Exception as e:
            logger.error("    → GPT-4o-mini call failed: %s", e)
            sentiment_analyses.append(
                SentimentAnalysis(
                    quarter=quarter,
                    management_sentiment=None,
                    market_sentiment=None,
                    gap=None,
                    reasoning=f"Analysis error: {str(e)}",
                    source_excerpts=[],
                    media_sources_found=media_source_urls,
                )
            )

    return {
        "sentiment_analyses": sentiment_analyses,
        "data_sources": data_sources,
        "status_message": "analyze_sentiment",
    }


if __name__ == "__main__":
    state = {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "quarters": ["Q1_2025"],
        "data_sources": {"Q1_2025": {"transcript": "fmp"}},
    }
    result = run(state)
    for sa in result["sentiment_analyses"]:
        print(sa.model_dump())
