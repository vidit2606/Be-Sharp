"""Outlook tab — bull vs bear case with risk/opportunity matrix."""
from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from ui.charts import risk_opportunity_scatter


def render(results: Dict[str, Any]) -> None:
    outlook = results.get("outlook")

    if not outlook:
        st.info("Outlook analysis not available.")
        return

    st.markdown("### Investment Outlook — Bull vs Bear Case")

    # ── Compact two-column bull / bear ────────────────────────────────────
    col_bull, col_bear = st.columns(2)

    with col_bull:
        st.markdown(
            """<div style="background-color:#0f3b1f; border:1px solid #22c55e;
                        border-radius:8px; padding:12px 16px;">
            <p style="color:#22c55e; font-weight:600; margin:0 0 8px 0;">🐂 Bull Case</p>""",
            unsafe_allow_html=True,
        )
        for point in outlook.get("bull_case", []):
            st.markdown(f"- {point}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_bear:
        st.markdown(
            """<div style="background-color:#3b0f0f; border:1px solid #ef4444;
                        border-radius:8px; padding:12px 16px;">
            <p style="color:#ef4444; font-weight:600; margin:0 0 8px 0;">🐻 Bear Case</p>""",
            unsafe_allow_html=True,
        )
        for point in outlook.get("bear_case", []):
            st.markdown(f"- {point}")
        st.markdown("</div>", unsafe_allow_html=True)

    st.divider()

    # ── Credibility and sentiment context ─────────────────────────────────
    col_c, col_s = st.columns(2)
    with col_c:
        st.markdown("**📊 Credibility Factor**")
        st.info(outlook.get("credibility_factor", "N/A"))

    with col_s:
        st.markdown("**💬 Sentiment Factor**")
        st.info(outlook.get("sentiment_factor", "N/A"))

    st.divider()

    # ── Risk / Opportunity matrix ──────────────────────────────────────────
    risks = outlook.get("risks", [])
    opportunities = outlook.get("opportunities", [])

    if risks or opportunities:
        st.markdown("### Risk & Opportunity Matrix")

        # Methodology note
        with st.expander("ℹ️ How impact and likelihood are calculated", expanded=False):
            st.markdown(
                """
**Likelihood (x-axis):** The AI estimates the probability that each risk or opportunity
materializes within the next four quarters, based on:
- Management's **historical execution pattern** (guidance accuracy scores across covered quarters)
- **Current competitive and macro context** from live research
- **Sentiment signals** — whether management appears overconfident or appropriately cautious

> 10% = tail risk · 30% = unlikely · 50% = uncertain · 70% = likely · 90% = near-certain

**Impact (y-axis):** The AI estimates the potential magnitude of the risk or opportunity
on the stock price and earnings if it does materialize, calibrated as:

> 10% = negligible (<2% stock impact) · 30% = minor (2–5%) · 50% = moderate (5–10%)
> 70% = significant (10–20%) · 90% = transformative (>20%)

**Reading the matrix:**
- 🔴 Upper-right quadrant → **highest-priority risks**: both likely and high-impact
- 🟢 Upper-right quadrant → **best opportunities**: likely to play out with meaningful upside
- Items in the lower-left are lower priority (low likelihood AND low impact)

*Scores are AI-generated estimates, not investment advice. Always consult a financial advisor.*
                """
            )

        fig = risk_opportunity_scatter(risks, opportunities)
        st.plotly_chart(fig, width="stretch", key="risk_scatter")

        # Lists below chart
        col_r, col_o = st.columns(2)
        with col_r:
            st.markdown("**Risks**")
            for r in risks:
                desc = r.get("description", str(r)) if isinstance(r, dict) else str(r)
                lh = r.get("likelihood", None) if isinstance(r, dict) else None
                imp = r.get("impact", None) if isinstance(r, dict) else None
                detail = ""
                if lh is not None and imp is not None:
                    detail = f" *(L: {lh:.0%} · I: {imp:.0%})*"
                st.markdown(f"🔴 {desc}{detail}")

        with col_o:
            st.markdown("**Opportunities**")
            for o in opportunities:
                desc = o.get("description", str(o)) if isinstance(o, dict) else str(o)
                lh = o.get("likelihood", None) if isinstance(o, dict) else None
                imp = o.get("impact", None) if isinstance(o, dict) else None
                detail = ""
                if lh is not None and imp is not None:
                    detail = f" *(L: {lh:.0%} · I: {imp:.0%})*"
                st.markdown(f"🟢 {desc}{detail}")
