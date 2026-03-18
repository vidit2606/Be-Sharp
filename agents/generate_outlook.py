"""Node 9 — generate_outlook: Bull vs bear case using credibility + live research."""
from __future__ import annotations

import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

import tools.polygon_client as polygon
import tools.tavily_client as tavily
from schemas.models import AnalysisState, CredibilityScore, Outlook, RiskItem, SentimentAnalysis

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0.2, model_provider="openai")
llm_outlook = llm.with_structured_output(Outlook)

SYSTEM_PROMPT = """You are a senior equity research analyst writing a balanced outlook for retail investors.

You will receive:
1. Management credibility analysis across quarters (guidance accuracy, transparency, conviction)
2. Sentiment gap analysis (management vs market/media coverage)
3. Current industry and competitive context from live research

BULL CASE (3-5 concise bullets in Axios style):
- Highlight tailwinds, growth catalysts, and execution strengths
- Reference HIGH credibility quarters as evidence of reliable management
- Use conservative management stance (negative sentiment gap) as a positive signal
- Cite specific metrics where management exceeded guidance

BEAR CASE (3-5 concise bullets in Axios style):
- Highlight headwinds, execution risks, and competitive threats
- Reference LOW credibility quarters as evidence of management overconfidence
- Use large positive sentiment gap as a red flag
- Cite specific quarters where guidance was significantly missed

RISKS (4-6 items): Specific headwinds, threats, and execution risks the company faces.
OPPORTUNITIES (4-6 items): Growth catalysts, tailwinds, and underappreciated drivers.

For EACH risk and opportunity, assign two scores:
  likelihood (0.0–1.0): probability this materializes in the next 4 quarters
    0.9 = near-certain ongoing trend  |  0.7 = likely given current trajectory
    0.5 = uncertain, could go either way  |  0.3 = possible but not probable  |  0.1 = tail risk
  impact (0.0–1.0): potential magnitude on stock price / earnings if it materializes
    0.9 = transformative (>20% stock impact)  |  0.7 = significant (10–20%)
    0.5 = moderate (5–10%)  |  0.3 = minor (2–5%)  |  0.1 = negligible (<2%)

  Base likelihood on: historical execution pattern from credibility scores, current macro, competitive dynamics.
  Base impact on: size of the opportunity/risk relative to total company revenue and earnings.

Be specific — reference actual quarters, scores, and companies from the data.
Do NOT fabricate company names, statistics, or events not present in the context."""

USER_PROMPT = """COMPANY: {company_name} ({ticker})
SECTOR: {sector}

CREDIBILITY SUMMARY:
{credibility_summary}

SENTIMENT GAP SUMMARY:
{sentiment_summary}

INDUSTRY & COMPETITIVE CONTEXT (live research):
{market_context}

Generate a balanced bull and bear case outlook."""


def _summarize_credibility(credibility_scores) -> str:
    if not credibility_scores:
        return "No credibility data available."
    lines = []
    for cs in credibility_scores:
        lines.append(
            f"- {cs.quarter}: Overall {cs.weighted_score:.0f}/100 "
            f"(Guidance: {cs.guidance_score:.0f}, "
            f"Transparency: {cs.transparency_score or 'N/A'}, "
            f"Conviction: {cs.conviction_score or 'N/A'})"
        )
    avg = sum(cs.weighted_score for cs in credibility_scores) / len(credibility_scores)
    lines.append(f"Average credibility: {avg:.0f}/100")
    return "\n".join(lines)


def _summarize_sentiment(sentiment_analyses) -> str:
    if not sentiment_analyses:
        return "No sentiment data available."
    lines = []
    for sa in sentiment_analyses:
        if sa.management_sentiment is not None and sa.market_sentiment is not None:
            lines.append(
                f"- {sa.quarter}: Management {sa.management_sentiment:+.2f}, "
                f"Market/Media {sa.market_sentiment:+.2f}, Gap {sa.gap:+.2f}"
            )
    if lines:
        avg_gap = sum(
            sa.gap for sa in sentiment_analyses if sa.gap is not None
        ) / max(1, sum(1 for sa in sentiment_analyses if sa.gap is not None))
        direction = "management more bullish" if avg_gap > 0 else "market/media more bullish"
        lines.append(f"Avg gap: {avg_gap:+.2f} ({direction})")
    return "\n".join(lines) or "Sentiment data insufficient."


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    company_name = state.get("company_name", ticker)
    credibility_scores = state.get("credibility_scores", [])
    sentiment_analyses = state.get("sentiment_analyses", [])

    logger.info("=== NODE 9: generate_outlook ===")

    # Get sector from Polygon
    company_info = polygon.get_company_info(ticker)
    sector = company_info.get("sector", "Unknown sector")
    if company_name == ticker:
        company_name = company_info.get("name", ticker)
    logger.info("  Company: %s | Sector: %s", company_name, sector)

    # Live market research
    logger.info("  Fetching live market context from Tavily...")
    market_context = tavily.search_outlook(company_name, ticker, sector)
    logger.info("  Market context: %d chars", len(market_context))

    credibility_summary = _summarize_credibility(credibility_scores)
    sentiment_summary = _summarize_sentiment(sentiment_analyses)

    logger.info("  Calling GPT-4o for bull/bear outlook...")
    try:
        result = llm_outlook.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_PROMPT.format(
                company_name=company_name,
                ticker=ticker,
                sector=sector,
                credibility_summary=credibility_summary,
                sentiment_summary=sentiment_summary,
                market_context=market_context[:5000],
            )),
        ])
        logger.info("  → Bull points: %d | Bear points: %d | Risks: %d | Opportunities: %d",
                    len(result.bull_case), len(result.bear_case), len(result.risks), len(result.opportunities))
        return {
            "outlook": result,
            "company_name": company_name,
            "status_message": "generate_outlook",
        }
    except Exception as e:
        logger.error("  → GPT-4o call failed: %s", e)
        return {
            "outlook": Outlook(
                bull_case=["Insufficient data for bull case analysis."],
                bear_case=["Insufficient data for bear case analysis."],
                credibility_factor=f"Error: {str(e)}",
                sentiment_factor="N/A",
                risks=[],
                opportunities=[],
            ),
            "company_name": company_name,
            "status_message": "generate_outlook",
        }


if __name__ == "__main__":
    from schemas.models import CredibilityScore, SentimentAnalysis
    state = {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "credibility_scores": [
            CredibilityScore(quarter="Q1_2024", guidance_score=80, transparency_score=70,
                             conviction_score=65, weighted_score=74, reasoning="Good")
        ],
        "sentiment_analyses": [
            SentimentAnalysis(quarter="Q1_2024", management_sentiment=0.4, market_sentiment=0.2,
                              gap=0.2, reasoning="Management slightly more bullish than market coverage", source_excerpts=[])
        ],
    }
    result = run(state)
    print(result["outlook"].model_dump())
