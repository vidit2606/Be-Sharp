"""Sentiment Analysis tab — per-quarter management vs market/media sentiment."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from ui.charts import sentiment_bar_chart


def _gap_color(gap: Optional[float]) -> str:
    """Return color emoji for gap value using unified thresholds."""
    if gap is None:
        return "⚪"
    if gap >= 0.75:
        return "🔴"
    if gap >= 0.25:
        return "🟡"
    if gap <= -0.25:
        return "🔵"
    return "🟢"


def _gap_interpretation(gap: float) -> tuple[str, str]:
    """Return (icon, message) based on gap value."""
    if gap >= 0.75:
        return "🔴", f"Management significantly more bullish than media coverage (gap: {gap:+.2f}). Red flag — watch for guidance misses ahead."
    if gap >= 0.25:
        return "🟡", f"Management slightly more optimistic than coverage (gap: {gap:+.2f}). Monitor — cross-check guidance accuracy."
    if gap <= -0.25:
        return "🔵", f"Management more conservative than media coverage (gap: {gap:+.2f}). Potential sandbagging — upside risk."
    return "🟢", f"Management and market/media sentiment broadly aligned (gap: {gap:+.2f})."


def _domain(url: str) -> str:
    """Extract a clean domain label from a URL for display."""
    try:
        from urllib.parse import urlparse
        host = urlparse(url).netloc.replace("www.", "")
        return host or url
    except Exception:
        return url


@st.cache_data(ttl=3600)
def _generate_sentiment_so_what(
    ticker: str,
    quarters_key: str,
    sentiment_summary: str,
) -> List[str]:
    """Generate holistic 'What This Means for Investors' bullets for sentiment."""
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage
        from pydantic import BaseModel, Field

        class _SentimentInsights(BaseModel):
            bullets: List[str] = Field(
                description="3-5 Axios-style 'so what' bullets for retail investors"
            )

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_insights = llm.with_structured_output(_SentimentInsights)

        system = """You are a financial analyst writing plain-English takeaways for retail investors.
Write in Axios bullet style: **Bold lead (the key point).** One follow-up sentence with specific evidence.
Be direct. No jargon. Tell investors what to DO with this information.
Focus on PATTERNS across quarters — not single-quarter trivia."""

        user = f"""COMPANY: {ticker}
QUARTERS: {quarters_key}

SENTIMENT DATA:
{sentiment_summary}

Generate 3-5 holistic 'What This Means for Investors' bullets about the OVERALL sentiment pattern.
Focus on: persistent gap direction, improving/worsening alignment, overconfidence patterns, sandbagging signals."""

        result = llm_insights.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return result.bullets
    except Exception:
        return []


def render(results: Dict[str, Any]) -> None:
    from ui.quarter_utils import fmt_quarter
    quarters = results.get("quarters", [])
    sentiment_analyses = results.get("sentiment_analyses", [])
    data_sources = results.get("data_sources", {})
    ticker = results.get("ticker", "")
    stock_movements = results.get("stock_movements", [])

    sentiment_map = {s["quarter"]: s for s in sentiment_analyses}

    if not sentiment_analyses:
        st.info("No sentiment analysis data available.")
        return

    st.markdown("### Sentiment Analysis — Management vs Market/Media Coverage")

    # ── Methodology expander ──────────────────────────────────────────────
    with st.expander("ℹ️ How are sentiment scores and gap colors calculated?", expanded=False):
        st.markdown(
            "Sentiment scores range from **−1.0** (very negative) to **+1.0** (very positive), "
            "scored by GPT-4o-mini from:\n\n"
            "- **Management Sentiment** — tone of prepared remarks in earnings call\n"
            "- **Market/Media Sentiment** — aggregate tone of post-earnings coverage "
            "(WSJ, FT, CNBC, Reuters, MarketWatch) in the 3-day window after earnings\n\n"
            "**Gap = Management − Market/Media** (signed subtraction)\n\n"
            "| Gap | Color | Signal |\n"
            "|---|---|---|\n"
            "| ≥ +0.75 | 🔴 | Management significantly more bullish — potential overconfidence |\n"
            "| +0.25 to +0.74 | 🟡 | Slightly more optimistic — monitor guidance accuracy |\n"
            "| −0.24 to +0.24 | 🟢 | Broadly aligned — healthy signal |\n"
            "| ≤ −0.25 | 🔵 | Management more conservative — potential sandbagging / upside risk |"
        )

    st.caption(
        "Sentiment ranges from **-1.0** (very negative) to **+1.0** (very positive). "
        "Gap = Management sentiment − Market/Media sentiment.  \n"
        "_Market/Media sentiment scored from post-earnings coverage: WSJ, FT, CNBC, Reuters, MarketWatch (3-day window)._"
    )

    # ── Summary table ──────────────────────────────────────────────────────
    summary_rows = []
    valid_sentiments = []
    for q in quarters:
        s = sentiment_map.get(q)
        if not s:
            continue
        mgmt = s.get("management_sentiment")
        market = s.get("market_sentiment")
        gap = s.get("gap")

        # Verify gap is signed subtraction (management - market)
        if mgmt is not None and market is not None and gap is not None:
            expected_gap = round(mgmt - market, 3)
            if abs(gap - expected_gap) > 0.01:
                gap = expected_gap  # Correct if LLM drifted

        def _fmt_score(v):
            if v is None:
                return "N/A"
            if v >= 0.2:
                return f"🟢 {v:+.2f}"
            if v <= -0.2:
                return f"🔴 {v:+.2f}"
            return f"🟡 {v:+.2f}"

        gap_icon = _gap_color(gap)
        summary_rows.append({
            "Quarter": fmt_quarter(q, stock_movements),
            "Management": _fmt_score(mgmt),
            "Market/Media": _fmt_score(market),
            "Gap": f"{gap_icon} {gap:+.2f}" if gap is not None else "N/A",
        })
        if mgmt is not None:
            valid_sentiments.append({**s, "gap": gap})

    if summary_rows:
        st.markdown("#### Summary")
        df_s = pd.DataFrame(summary_rows)
        st.dataframe(
            df_s,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Quarter": st.column_config.TextColumn("Quarter", width="small"),
                "Management": st.column_config.TextColumn("Management", width="medium"),
                "Market/Media": st.column_config.TextColumn("Market/Media", width="medium"),
                "Gap": st.column_config.TextColumn("Gap (Mgmt − Mkt)", width="medium"),
            },
        )
        st.markdown("")

        # ── Holistic So What bullets ──────────────────────────────────────
        sentiment_summary_text = "\n".join(
            f"- {r['Quarter']}: Mgmt {r['Management']}, Market {r['Market/Media']}, Gap {r['Gap']}"
            for r in summary_rows
        )
        quarters_key = ", ".join(quarters)
        so_what = _generate_sentiment_so_what(ticker, quarters_key, sentiment_summary_text)
        if so_what:
            st.markdown("#### 📌 What This Means for Investors")
            for bullet in so_what:
                st.markdown(f"- {bullet}")
            st.markdown("")

    # ── Overall chart ──────────────────────────────────────────────────────
    if valid_sentiments:
        fig = sentiment_bar_chart(valid_sentiments, per_quarter=True)
        st.plotly_chart(fig, width="stretch", key="sentiment_main")
    else:
        st.info("Insufficient sentiment data for chart.")

    st.divider()

    # ── Per-quarter breakdown ──────────────────────────────────────────────
    st.markdown("#### Per-Quarter Analysis")
    for quarter in quarters:
        s = sentiment_map.get(quarter)
        if not s:
            continue

        mgmt = s.get("management_sentiment")
        market = s.get("market_sentiment")
        gap = s.get("gap")

        # Verify/correct signed gap
        if mgmt is not None and market is not None and gap is not None:
            expected_gap = round(mgmt - market, 3)
            if abs(gap - expected_gap) > 0.01:
                gap = expected_gap

        with st.expander(f"**{fmt_quarter(quarter, stock_movements)}**", expanded=False):
            if data_sources.get(quarter, {}).get("transcript") == "missing" and not market:
                st.warning("⚠️ Transcript and media coverage data unavailable.")
                continue

            if mgmt is None and market is None:
                st.warning("Sentiment scores unavailable for this quarter.")
                continue

            # Scores row
            col1, col2, col3 = st.columns(3)
            col1.metric(
                "Management Sentiment",
                f"{mgmt:+.2f}" if mgmt is not None else "N/A",
                help="Prepared remarks tone: -1 pessimistic, +1 optimistic",
            )
            col2.metric(
                "Market/Media Sentiment",
                f"{market:+.2f}" if market is not None else "N/A",
                help="Post-earnings coverage tone (WSJ, FT, CNBC, Reuters, MarketWatch): -1 negative, +1 positive",
            )
            if gap is not None:
                col3.metric(
                    "Sentiment Gap",
                    f"{gap:+.2f}",
                    delta=f"{'Mgmt more bullish' if gap > 0 else 'Market more bullish'}",
                    delta_color="off",
                )
            else:
                col3.metric("Sentiment Gap", "N/A")

            # Gap interpretation
            if gap is not None:
                icon, msg = _gap_interpretation(gap)
                st.markdown(f"{icon} {msg}")

            st.markdown("---")

            # ── Management summary (Axios bullets) ────────────────────────
            mgmt_summary = s.get("management_summary", [])
            if mgmt_summary:
                st.markdown("**📢 Management Tone**")
                for bullet in mgmt_summary:
                    st.markdown(f"- {bullet}")
            elif s.get("reasoning"):
                st.markdown("**📢 Management Tone**")
                st.markdown(s["reasoning"])

            st.markdown("")

            # ── Market/media summary (Axios bullets) ──────────────────────
            media_summary = s.get("media_summary", [])
            media_sources = s.get("media_sources_found", [])

            if media_summary:
                st.markdown("**📰 Market/Media Coverage**")
                for bullet in media_summary:
                    st.markdown(f"- {bullet}")

            # ── Article source links ──────────────────────────────────────
            # Use sentiment_article_urls from data_sources if stored,
            # fall back to media_sources_found from the analysis
            article_urls = (
                data_sources.get(quarter, {}).get("sentiment_article_urls")
                or media_sources
            )
            if article_urls:
                if isinstance(article_urls, str):
                    import json
                    try:
                        article_urls = json.loads(article_urls)
                    except Exception:
                        article_urls = [article_urls]
                if article_urls:
                    st.markdown("**📎 Sources**")
                    links = " · ".join(
                        f"[{_domain(url)}]({url})"
                        for url in article_urls[:3]
                        if url
                    )
                    st.markdown(f"<small>{links}</small>", unsafe_allow_html=True)
            elif not media_summary:
                st.caption("No market/media coverage data available for this quarter.")

        st.markdown("")
