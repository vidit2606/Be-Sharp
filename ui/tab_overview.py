"""Overview tab — company summary, credibility gauge, sentiment bar, stock+credibility chart."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st
from pydantic import BaseModel, Field

from ui.charts import (
    credibility_trend_chart,
    gauge_chart,
    sentiment_bar_chart,
    stock_credibility_chart,
    sub_scores_bar,
)


# ---------------------------------------------------------------------------
# LLM-generated company brief (cached)
# ---------------------------------------------------------------------------

class _CompanyBrief(BaseModel):
    revenue_drivers: List[str] = Field(description="2-3 Axios-style bullets on revenue streams/drivers")
    cost_drivers: List[str] = Field(description="2-3 Axios-style bullets on main cost drivers")
    key_issues: List[str] = Field(description="2-3 Axios-style bullets on key issues in the covered quarters")


class _OverviewInsights(BaseModel):
    credibility_takeaways: List[str] = Field(description="2-3 Axios-style 'so what' bullets for retail investors on the credibility score")
    sentiment_takeaways: List[str] = Field(description="2-3 Axios-style 'so what' bullets for retail investors on the management vs market/media sentiment gap")


@st.cache_data(ttl=3600)
def _generate_company_brief(
    ticker: str,
    description: str,
    quarters: List[str],
    guidance_summary: str,
) -> Optional[_CompanyBrief]:
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_brief = llm.with_structured_output(_CompanyBrief)

        system = """You are a financial analyst writing a company brief.
Write in Axios bullet style: **Bold lead sentence.** One concise follow-up sentence.
Be specific — use numbers, product names, and quarter references where available.
Do NOT use vague language. Each bullet must be self-contained and scannable."""

        user = f"""COMPANY: {ticker}
DESCRIPTION: {description}
QUARTERS COVERED: {', '.join(quarters)}
QUARTERLY ISSUES SUMMARY:
{guidance_summary}

Generate:
1. REVENUE DRIVERS — 2-3 bullets on what drives this company's revenue
2. COST DRIVERS — 2-3 bullets on what drives this company's costs
3. KEY ISSUES — 2-3 bullets on the most important issues/risks observed in the covered quarters (draw from the quarterly summary above)"""

        return llm_brief.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    except Exception:
        return None


@st.cache_data(ttl=3600)
def _generate_overview_insights(
    ticker: str,
    avg_score: float,
    avg_guidance: Optional[float],
    avg_transparency: Optional[float],
    avg_conviction: Optional[float],
    per_quarter_scores: str,
    avg_gap: float,
    sentiment_per_quarter: str,
) -> Optional[_OverviewInsights]:
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_insights = llm.with_structured_output(_OverviewInsights)

        system = """You are a financial analyst writing plain-English takeaways for retail investors.
Write in Axios bullet style: **Bold lead.** One follow-up sentence with specific evidence.
Be direct and concrete. No jargon. Tell investors what to DO with this information."""

        user = f"""COMPANY: {ticker}

MANAGEMENT CREDIBILITY:
- Overall score: {avg_score:.0f}/100
- Guidance accuracy: {f'{avg_guidance:.0f}/100' if avg_guidance else 'N/A'}
- Transparency: {f'{avg_transparency:.0f}/100' if avg_transparency else 'N/A'}
- Conviction: {f'{avg_conviction:.0f}/100' if avg_conviction else 'N/A'}
- Per-quarter breakdown:
{per_quarter_scores}

MANAGEMENT VS MARKET/MEDIA REACTION:
- Average sentiment gap: {avg_gap:+.2f} (positive = management more bullish than media)
- Per-quarter sentiment:
{sentiment_per_quarter}

Generate:
1. CREDIBILITY TAKEAWAYS — 2-3 "so what" bullets for retail investors on what these credibility scores mean
2. SENTIMENT TAKEAWAYS — 2-3 "so what" bullets on what the management vs market/media gap means for investors"""

        return llm_insights.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    except Exception:
        return None


def _build_guidance_summary(results: Dict) -> str:
    guidance_scores = results.get("guidance_scores", [])
    if not guidance_scores:
        return "No quarterly data available."
    lines = []
    for g in guidance_scores:
        q = g["quarter"] if isinstance(g, dict) else g.quarter
        score = g["score"] if isinstance(g, dict) else g.score
        reasoning = g["reasoning"] if isinstance(g, dict) else g.reasoning
        lines.append(f"- {q} (guidance score {score:.0f}/100): {reasoning[:200]}")
    return "\n".join(lines)


def _render_brief_section(title: str, bullets: List[str]) -> None:
    st.markdown(f"**{title}**")
    for bullet in bullets:
        st.markdown(f"- {bullet}")


def _render_takeaways(bullets: List[str]) -> None:
    for bullet in bullets:
        st.markdown(f"- {bullet}")


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(results: Dict[str, Any]) -> None:
    ticker = results.get("ticker", "")
    company_name = results.get("company_name", ticker)
    credibility_scores = results.get("credibility_scores", [])
    sentiment_analyses = results.get("sentiment_analyses", [])
    raw_prices = results.get("raw_prices", {})
    quarters = results.get("quarters", [])
    stock_movements = results.get("stock_movements", [])

    # ---- Company header ----
    import tools.polygon_client as polygon
    info = polygon.get_company_info(ticker)

    st.markdown(f"## {info.get('name', company_name)}")
    sector = info.get("sector", "N/A")
    exchange = info.get("exchange", "N/A")
    st.caption(f"`{ticker}` · {sector} · {exchange}")

    st.divider()

    # ---- Company brief (LLM-generated, Axios style) ----
    description = info.get("description", "")
    if description:
        guidance_summary = _build_guidance_summary(results)
        brief = _generate_company_brief(ticker, description, quarters, guidance_summary)

        if brief:
            col_rev, col_cost, col_issues = st.columns(3)
            with col_rev:
                _render_brief_section("Revenue Drivers", brief.revenue_drivers)
            with col_cost:
                _render_brief_section("Cost Drivers", brief.cost_drivers)
            with col_issues:
                _render_brief_section(f"Key Issues ({quarters[-1]}–{quarters[0]})", brief.key_issues)
        else:
            st.caption(description[:300] + "...")

    st.divider()

    # ---- Compute averages ----
    avg_score = (
        sum(cs["weighted_score"] for cs in credibility_scores) / len(credibility_scores)
        if credibility_scores else 0.0
    )
    avg_guidance = (
        sum(cs["guidance_score"] for cs in credibility_scores) / len(credibility_scores)
        if credibility_scores else None
    )
    avg_transparency = (
        sum(cs["transparency_score"] for cs in credibility_scores if cs.get("transparency_score") is not None)
        / max(1, sum(1 for cs in credibility_scores if cs.get("transparency_score") is not None))
        if credibility_scores else None
    )
    avg_conviction = (
        sum(cs["conviction_score"] for cs in credibility_scores if cs.get("conviction_score") is not None)
        / max(1, sum(1 for cs in credibility_scores if cs.get("conviction_score") is not None))
        if credibility_scores else None
    )

    valid_sentiments = [s for s in sentiment_analyses if s.get("management_sentiment") is not None]
    avg_gap = (
        sum(s["gap"] for s in valid_sentiments if s.get("gap") is not None) / len(valid_sentiments)
        if valid_sentiments else 0.0
    )

    # Pre-build text summaries for LLM insights
    per_quarter_scores = "\n".join(
        f"  - {cs['quarter']}: {cs['weighted_score']:.0f}/100"
        for cs in credibility_scores
    ) or "No data"
    sentiment_per_quarter = "\n".join(
        f"  - {s['quarter']}: mgmt {s.get('management_sentiment', 0):+.2f}, market {s.get('market_sentiment', 0):+.2f}, gap {s.get('gap', 0):+.2f}"
        for s in valid_sentiments
    ) or "No data"

    # Generate both insight blocks in one cached LLM call
    insights = _generate_overview_insights(
        ticker, avg_score, avg_guidance, avg_transparency, avg_conviction,
        per_quarter_scores, avg_gap, sentiment_per_quarter,
    ) if credibility_scores else None

    # ---- Credibility methodology expander ----
    with st.expander("ℹ️ How is the Credibility Score calculated?", expanded=False):
        st.markdown(
            "The **B# Credibility Score** (0–100) is a weighted composite of three sub-scores measured "
            "from earnings call transcripts and SEC filings:\n\n"
            "| Component | Weight | What it measures |\n"
            "|---|---|---|\n"
            "| 🎯 **Guidance Accuracy** | 50% | Did management deliver on EPS and Revenue estimates from the prior quarter? |\n"
            "| 🗣️ **Transparency** | 25% | Does management answer analyst questions directly, or pivot and use jargon? |\n"
            "| 💬 **Conviction** | 25% | Does management commit to forward guidance with confidence, or hedge excessively? |\n\n"
            "**Color thresholds:** 🟢 ≥75 · 🟡 50–74 · 🔴 <50"
        )

    # ---- Overall credibility gauge ----
    st.markdown("### Management Credibility Rating")
    col_gauge, col_detail = st.columns([1, 1])

    with col_gauge:
        fig_gauge = gauge_chart(round(avg_score, 1), title="Overall Credibility Score")
        st.plotly_chart(fig_gauge, width="stretch", key="gauge_overall")

    with col_detail:
        st.markdown("**Sub-score Breakdown (avg across quarters)**")
        fig_bar = sub_scores_bar(avg_guidance, avg_transparency, avg_conviction)
        st.plotly_chart(fig_bar, width="stretch", key="subscores_bar")

        st.markdown("**Per-quarter credibility**")
        if credibility_scores:
            fig_trend = credibility_trend_chart(credibility_scores, stock_movements)
            st.plotly_chart(fig_trend, width="stretch", key="credibility_trend")

    # "So what" for credibility
    if insights and insights.credibility_takeaways:
        st.markdown("**What this means for investors**")
        _render_takeaways(insights.credibility_takeaways)

    st.divider()

    # ---- Sentiment comparison ----
    st.markdown("### Management vs Market/Media Reaction")
    if valid_sentiments:
        fig_sentiment = sentiment_bar_chart(valid_sentiments)
        st.plotly_chart(fig_sentiment, width="stretch", key="sentiment_overview")

        if avg_gap >= 0.75:
            st.warning(f"⚠️ Management significantly more bullish than market/media coverage (avg gap: {avg_gap:+.2f}). Watch for overconfidence.")
        elif avg_gap >= 0.25:
            st.warning(f"🟡 Management slightly more optimistic than coverage (avg gap: {avg_gap:+.2f}). Monitor guidance accuracy.")
        elif avg_gap <= -0.25:
            st.success(f"🔵 Management more conservative than market/media coverage (avg gap: {avg_gap:+.2f}). Potential upside — possible sandbagging.")
        else:
            st.info(f"🟢 Management and market/media reaction broadly aligned (avg gap: {avg_gap:+.2f}).")

        # Only show sentiment takeaways if there's something anomalous to surface
        has_anomaly = (
            avg_gap >= 0.25 or avg_gap <= -0.25
            or any(s.get("gap", 0) is not None and (s.get("gap", 0) >= 0.75 or s.get("gap", 0) <= -0.25) for s in valid_sentiments)
            or any(s.get("management_sentiment") is not None and s.get("management_sentiment", 0) < -0.1 for s in valid_sentiments)
        )
        if has_anomaly and insights and insights.sentiment_takeaways:
            st.markdown("**What this means for investors**")
            _render_takeaways(insights.sentiment_takeaways)
    else:
        st.info("Sentiment data unavailable — transcripts may be missing.")

    st.divider()

    # ---- Stock price vs credibility ----
    st.markdown("### Stock Price vs Credibility Score")
    if raw_prices and credibility_scores:
        fig_stock = stock_credibility_chart(raw_prices, credibility_scores, quarters, stock_movements)
        st.plotly_chart(fig_stock, width="stretch", key="stock_credibility")
    else:
        st.info("Stock price data unavailable.")
