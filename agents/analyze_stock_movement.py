"""Node 8 — analyze_stock_movement: 3-day price swing around earnings dates."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

import tools.polygon_client as polygon
import tools.qdrant_client as qdrant
import tools.tavily_client as tavily
from schemas.models import AnalysisState, StockMovement

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")


class _ExplanationOutput(BaseModel):
    explanation: str = Field(description="2-3 sentence narrative explanation of the stock price swing")


llm_explain = llm.with_structured_output(_ExplanationOutput)

SYSTEM_PROMPT = """You are a financial analyst explaining why a stock moved on earnings day.

Given the earnings date, 3-day price swing, guidance results, and news context,
write a concise 2-3 sentence explanation of what drove the stock movement.

Focus on: guidance beats/misses, unexpected items, macro context, analyst reaction.
Be specific — reference actual numbers from the context if available.
Do NOT speculate beyond the provided information."""

USER_PROMPT = """TICKER: {ticker}
QUARTER: {quarter}
EARNINGS DATE: {earnings_date}
3-DAY SWING: {swing_pct:.1f}%
PRICE BEFORE: ${price_before:.2f} → PRICE AFTER: ${price_after:.2f}

GUIDANCE CONTEXT:
{guidance_context}

NEWS CONTEXT:
{news_context}

Explain the stock price movement in 2-3 sentences."""


def _find_price_around_date(ohlcv_list: List[Dict], target_date: str, offset_days: int) -> Optional[float]:
    """Find the closing price closest to target_date + offset_days."""
    if not ohlcv_list:
        return None

    target_dt = datetime.strptime(target_date, "%Y-%m-%d") + timedelta(days=offset_days)
    # Search within a 5-day window
    for delta in range(0, 6):
        for direction in [1, -1]:
            candidate = (target_dt + timedelta(days=delta * direction)).strftime("%Y-%m-%d")
            for bar in ohlcv_list:
                bar_date = datetime.fromtimestamp(bar["t"] / 1000).strftime("%Y-%m-%d")
                if bar_date == candidate:
                    return bar["c"]
    return None


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    quarters = state["quarters"]
    raw_prices = state.get("raw_prices", {})
    guidance_scores = state.get("guidance_scores", [])
    data_sources = state.get("data_sources", {})

    logger.info("=== NODE 8: analyze_stock_movement ===")
    guidance_map = {g.quarter: g for g in guidance_scores}
    stock_movements: List[StockMovement] = []

    for quarter in quarters:
        logger.info("  Processing stock movement for %s", quarter)
        # Get earnings date
        earnings_date = polygon.get_earnings_date(ticker, quarter)
        logger.info("    Earnings date: %s", earnings_date or "not found")
        if not earnings_date:
            stock_movements.append(
                StockMovement(
                    quarter=quarter,
                    earnings_date="Unknown",
                    price_t_minus_1=None,
                    price_t0=None,
                    price_t_plus_1=None,
                    swing_pct=None,
                    explanation="Earnings date could not be determined.",
                )
            )
            continue

        ohlcv = raw_prices.get(quarter, [])

        # Fetch broader OHLCV if needed (±10 days around earnings)
        if not ohlcv:
            window_start = (datetime.strptime(earnings_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
            window_end = (datetime.strptime(earnings_date, "%Y-%m-%d") + timedelta(days=10)).strftime("%Y-%m-%d")
            ohlcv = polygon.get_ohlcv(ticker, window_start, window_end)

        price_t_minus_1 = _find_price_around_date(ohlcv, earnings_date, -1)
        price_t0 = _find_price_around_date(ohlcv, earnings_date, 0)
        price_t_plus_1 = _find_price_around_date(ohlcv, earnings_date, 1)

        # Calculate swing
        swing_pct = None
        if price_t_minus_1 and price_t_plus_1 and price_t_minus_1 > 0:
            swing_pct = round((price_t_plus_1 - price_t_minus_1) / price_t_minus_1 * 100, 2)
        logger.info("    Prices → t-1: %s | t0: %s | t+1: %s | swing: %s%%",
                    f"${price_t_minus_1:.2f}" if price_t_minus_1 else "N/A",
                    f"${price_t0:.2f}" if price_t0 else "N/A",
                    f"${price_t_plus_1:.2f}" if price_t_plus_1 else "N/A",
                    f"{swing_pct:+.2f}" if swing_pct is not None else "N/A")

        # Build context for LLM explanation
        guidance = guidance_map.get(quarter)
        guidance_context = guidance.reasoning if guidance else "No guidance data available."

        # News context from Qdrant or Tavily
        news_chunks = qdrant.similarity_search(
            f"{ticker} earnings results stock reaction",
            ticker=ticker,
            quarter=quarter,
            doc_type="news",
            k=4,
        )
        news_context = "\n\n".join(filter(None, news_chunks))
        if not news_context:
            news_context = tavily.search_earnings_news(ticker, earnings_date)[:2000]

        if not news_context:
            news_context = "No earnings-day news context available."

        logger.info("    News context: %d chars | Calling GPT-4o-mini for explanation...", len(news_context))
        try:
            explanation_result = llm_explain.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=USER_PROMPT.format(
                    ticker=ticker,
                    quarter=quarter,
                    earnings_date=earnings_date,
                    swing_pct=swing_pct or 0,
                    price_before=price_t_minus_1 or 0,
                    price_after=price_t_plus_1 or 0,
                    guidance_context=guidance_context[:1500],
                    news_context=news_context[:2000],
                )),
            ])
            explanation = explanation_result.explanation
            logger.info("    → Explanation generated (%d chars)", len(explanation))
        except Exception as e:
            logger.error("    → GPT-4o-mini call failed: %s", e)
            explanation = f"Explanation unavailable: {str(e)}"

        stock_movements.append(
            StockMovement(
                quarter=quarter,
                earnings_date=earnings_date,
                price_t_minus_1=price_t_minus_1,
                price_t0=price_t0,
                price_t_plus_1=price_t_plus_1,
                swing_pct=swing_pct,
                explanation=explanation,
            )
        )

    return {
        "stock_movements": stock_movements,
        "status_message": "analyze_stock_movement",
    }


if __name__ == "__main__":
    state = {
        "ticker": "AAPL",
        "quarters": ["Q1_2024"],
        "raw_prices": {},
        "guidance_scores": [],
        "data_sources": {},
    }
    result = run(state)
    for sm in result["stock_movements"]:
        print(sm.model_dump())
