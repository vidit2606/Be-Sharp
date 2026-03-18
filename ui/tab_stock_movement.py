"""Stock Movement tab — candlestick with earnings annotations and credibility overlay."""
from __future__ import annotations

import re
from typing import Any, Dict, List

import streamlit as st

from ui.charts import earnings_candlestick


@st.cache_data(ttl=3600)
def _generate_stock_so_what(
    ticker: str,
    quarters_key: str,
    movements_summary: str,
) -> List[str]:
    """Generate holistic 'What This Means for Investors' bullets for stock movements."""
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage
        from pydantic import BaseModel, Field

        class _StockInsights(BaseModel):
            bullets: List[str] = Field(
                description="3-5 Axios-style 'so what' bullets for retail investors"
            )

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_insights = llm.with_structured_output(_StockInsights)

        system = """You are a financial analyst writing plain-English takeaways for retail investors.
Write in Axios bullet style: **Bold lead (the key point).** One follow-up sentence with specific evidence.
Be direct. No jargon. Tell investors what to DO with this information.
Focus on PATTERNS across quarters — not single-quarter trivia."""

        user = f"""COMPANY: {ticker}
QUARTERS: {quarters_key}

EARNINGS REACTION DATA:
{movements_summary}

Generate 3-5 holistic 'What This Means for Investors' bullets about the OVERALL stock movement pattern.
Focus on: consistent reaction direction, post-earnings drift patterns, earnings surprise trends,
credibility-price relationship (does high management credibility predict better stock reactions?),
and any red flags investors should watch for."""

        result = llm_insights.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return result.bullets
    except Exception:
        return []


def _clean_explanation(text: str) -> str:
    """Fix missing spaces between digits and letters in LLM-generated explanations.

    Handles cases like '1.85versustheforecasted1.76' → '1.85 versus the forecasted 1.76'.
    """
    if not text:
        return text
    # digit immediately followed by a letter: "1.85versus" → "1.85 versus"
    text = re.sub(r"(\d)([A-Za-z])", r"\1 \2", text)
    # letter immediately followed by a digit: "forecasted1" → "forecasted 1"
    text = re.sub(r"([A-Za-z])(\d)", r"\1 \2", text)
    # collapse any double spaces introduced
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def render(results: Dict[str, Any]) -> None:
    from ui.quarter_utils import fmt_quarter
    ticker = results.get("ticker", "")
    quarters = results.get("quarters", [])
    stock_movements = results.get("stock_movements", [])
    credibility_scores = results.get("credibility_scores", [])
    raw_prices = results.get("raw_prices", {})

    st.markdown("### Stock Price Movement Around Earnings")
    st.caption(
        "Vertical dashed lines mark earnings dates. "
        "🟢 Green = positive swing · 🔴 Red = negative swing. "
        "Blue dotted line = credibility score (right axis)."
    )

    if not raw_prices:
        st.info("Stock price data unavailable.")
    else:
        fig = earnings_candlestick(raw_prices, stock_movements, credibility_scores, quarters)
        st.plotly_chart(fig, width="stretch", key="candlestick")

    # ── What This Means for Investors (LLM holistic bullets) ─────────────
    if stock_movements:
        credibility_map = {cs["quarter"]: cs for cs in credibility_scores}
        movements_lines = []
        for sm in stock_movements:
            q = sm.get("quarter", "")
            swing = sm.get("swing_pct")
            ed = sm.get("earnings_date", "Unknown")
            cr = credibility_map.get(q, {})
            cred_score = cr.get("weighted_score")
            movements_lines.append(
                f"- {fmt_quarter(q, stock_movements)}: earnings {ed}, "
                f"3-day swing {f'{swing:+.1f}%' if swing is not None else 'N/A'}, "
                f"credibility score {f'{cred_score:.0f}/100' if cred_score is not None else 'N/A'}"
            )
        movements_summary = "\n".join(movements_lines)
        quarters_key = ", ".join(quarters)

        so_what = _generate_stock_so_what(ticker, quarters_key, movements_summary)
        if so_what:
            st.markdown("#### 📌 What This Means for Investors")
            for bullet in so_what:
                st.markdown(f"- {bullet}")

    st.divider()

    # Per-quarter earnings day summary
    st.markdown("### Earnings Day Breakdown")
    movement_map = {m["quarter"]: m for m in stock_movements}

    for quarter in quarters:
        sm = movement_map.get(quarter)
        if not sm:
            continue

        swing = sm.get("swing_pct")
        ed = sm.get("earnings_date", "Unknown")
        p_before = sm.get("price_t_minus_1")
        p0 = sm.get("price_t0")
        p_after = sm.get("price_t_plus_1")

        swing_str = f"{swing:+.1f}%" if swing is not None else "N/A"
        swing_icon = "🟢" if (swing or 0) > 0 else "🔴" if (swing or 0) < 0 else "⚪"

        # Intraday move: earnings day close vs day before close
        intraday_pct = (
            (p0 - p_before) / p_before * 100
            if p0 and p_before and p_before != 0 else None
        )

        with st.expander(f"**{fmt_quarter(quarter, stock_movements)}** — Earnings: {ed} | 3-day swing: {swing_icon} {swing_str}", expanded=False):
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Earnings Date", ed)
            col2.metric("Day Before", f"${p_before:.2f}" if p_before else "N/A")
            col3.metric(
                "Earnings Day",
                f"${p0:.2f}" if p0 else "N/A",
                delta=f"{intraday_pct:+.1f}% intraday" if intraday_pct is not None else None,
            )
            col4.metric(
                "Day After",
                f"${p_after:.2f}" if p_after else "N/A",
                delta=f"{swing:+.1f}%" if swing is not None else None,
            )

            if sm.get("explanation"):
                st.markdown(f"**Why it moved:** {_clean_explanation(sm['explanation'])}")
            else:
                st.caption("No explanation available.")

        st.markdown("")
