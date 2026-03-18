"""Transparency tab — transparency and conviction scores with phrase-level excerpts."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from ui.charts import gauge_chart


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _score_badge(score: Optional[float], transcript_ok: bool = True) -> str:
    if score is None or not transcript_ok:
        return "N/A"
    if score >= 75:
        return f"🟢 {score:.0f}"
    if score >= 50:
        return f"🟡 {score:.0f}"
    return f"🔴 {score:.0f}"


def _extract_sentence(phrase: str, excerpts: List[str]) -> Optional[str]:
    """Return the first sentence in any excerpt that contains the phrase (case-insensitive)."""
    phrase_lower = phrase.lower().strip()
    for excerpt in excerpts:
        sentences = re.split(r"(?<=[.!?])\s+", excerpt.strip())
        for sent in sentences:
            if phrase_lower in sent.lower():
                return sent.strip()[:280]
    return None


def _quarter_source_links(ticker: str, quarter: str, data_sources: Optional[Dict] = None) -> str:
    q_num = int(quarter.split("_")[0].replace("Q", ""))
    t = ticker.upper()
    form_type = "10-K" if q_num == 4 else "10-Q"

    src = (data_sources or {}).get(quarter, {})
    transcript_url = src.get("transcript_url", "")
    sec_filing_url = src.get("sec_filing_url", "")

    if transcript_url:
        transcript_link = f"[🎙️ Earnings Call Transcript]({transcript_url})"
    else:
        transcript_link = (
            f"[🎙️ Earnings Call Transcript]"
            f"(https://seekingalpha.com/symbol/{t}/earnings)"
        )

    if sec_filing_url:
        sec_link = f"[📋 SEC {form_type} Filing]({sec_filing_url})"
    else:
        sec_link = (
            f"[📋 SEC {form_type} Filing]"
            f"(https://www.sec.gov/cgi-bin/browse-edgar"
            f"?action=getcompany&CIK={t}&type={form_type}&dateb=&owner=include&count=10)"
        )

    return f"{transcript_link} · {sec_link}"


def _show_phrase_list(
    icon: str,
    header: str,
    phrases: List[str],
    excerpts: List[str],
    ticker: str,
    quarter: str,
    empty_caption: str = "None detected",
    limit: int = 6,
    data_sources: Optional[Dict] = None,
) -> None:
    """Render a labelled list of phrases with source link. No inline gray sub-text."""
    st.markdown(f"{icon} **{header}**")
    if not phrases:
        st.caption(empty_caption)
        return

    for phrase in phrases[:limit]:
        st.markdown(f"- *\"{phrase}\"*")

    links = _quarter_source_links(ticker, quarter, data_sources=data_sources)
    st.markdown(
        f"<small>📎 Source: {links}</small>",
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=3600)
def _generate_transparency_so_what(
    ticker: str,
    quarters_key: str,
    scores_summary: str,
) -> List[str]:
    """Generate holistic 'What This Means for Investors' bullets for transparency/conviction."""
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage
        from pydantic import BaseModel, Field

        class _TransparencyInsights(BaseModel):
            bullets: List[str] = Field(
                description="3-5 Axios-style 'so what' bullets for retail investors"
            )

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_insights = llm.with_structured_output(_TransparencyInsights)

        system = """You are a financial analyst writing plain-English takeaways for retail investors.
Write in Axios bullet style: **Bold lead (the key point).** One follow-up sentence with specific evidence.
Be direct. No jargon. Tell investors what to DO with this information.
Focus on PATTERNS across quarters — not single-quarter trivia."""

        user = f"""COMPANY: {ticker}
QUARTERS: {quarters_key}

TRANSPARENCY & CONVICTION SCORES:
{scores_summary}

Generate 3-5 holistic 'What This Means for Investors' bullets about the OVERALL pattern.
Focus on: consistent evasion patterns, improving/worsening communication, hedging vs confident language trends."""

        result = llm_insights.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return result.bullets
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(results: Dict[str, Any]) -> None:
    from ui.quarter_utils import fmt_quarter
    ticker = results.get("ticker", "")
    quarters = results.get("quarters", [])
    transparency_scores = results.get("transparency_scores", [])
    conviction_scores = results.get("conviction_scores", [])
    data_sources = results.get("data_sources", {})
    stock_movements = results.get("stock_movements", [])

    trans_map = {t["quarter"]: t for t in transparency_scores}
    conv_map = {c["quarter"]: c for c in conviction_scores}

    if not transparency_scores and not conviction_scores:
        st.info("No transparency or conviction data available.")
        return

    st.markdown("### Transparency & Conviction Analysis")

    # ── Methodology expander ──────────────────────────────────────────────
    with st.expander("ℹ️ How are these scores calculated?", expanded=False):
        st.markdown(
            "**Transparency Score** (0–100) measures how openly management responds during analyst Q&A:\n\n"
            "- **Evasion Events** — direct questions answered with pivots, non-answers, or topic changes\n"
            "- **Jargon Density** — ratio of corporate buzzwords / boilerplate to total words\n"
            "- **Topic Pivots** — times management shifts subject away from a probing question\n\n"
            "**Conviction Score** (0–100) measures confidence in forward guidance:\n\n"
            "- **Hedging Phrases** — language that qualifies or walks back commitments (e.g. *'subject to market conditions'*)\n"
            "- **Confident Phrases** — direct, numbers-backed commitments (e.g. *'we expect X% growth'*)\n\n"
            "**Color thresholds:** 🟢 ≥75 (strong) · 🟡 50–74 (mixed) · 🔴 <50 (weak)"
        )

    st.caption(
        "**Transparency**: How openly management answers analyst questions. "
        "**Conviction**: How confidently management commits to its forward guidance."
    )

    # ── Summary table ──────────────────────────────────────────────────────
    summary_rows = []
    for q in quarters:
        t = trans_map.get(q)
        c = conv_map.get(q)
        t_score = t["score"] if t else None
        c_score = c["score"] if c else None
        transcript_ok = data_sources.get(q, {}).get("transcript") != "missing"

        summary_rows.append({
            "Quarter": fmt_quarter(q, stock_movements),
            "Transparency": _score_badge(t_score, transcript_ok),
            "Conviction": _score_badge(c_score, transcript_ok),
        })

    if summary_rows:
        st.markdown("#### Summary")
        df_s = pd.DataFrame(summary_rows)
        st.dataframe(
            df_s,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Quarter": st.column_config.TextColumn("Quarter", width="small"),
                "Transparency": st.column_config.TextColumn("Transparency /100", width="medium"),
                "Conviction": st.column_config.TextColumn("Conviction /100", width="medium"),
            },
        )
        st.markdown("")

        # ── Holistic So What bullets ──────────────────────────────────────
        scores_summary_text = "\n".join(
            f"- {q}: Transparency {_score_badge(trans_map.get(q, {}).get('score') if trans_map.get(q) else None, data_sources.get(q, {}).get('transcript') != 'missing')}, "
            f"Conviction {_score_badge(conv_map.get(q, {}).get('score') if conv_map.get(q) else None, data_sources.get(q, {}).get('transcript') != 'missing')}"
            for q in quarters
        )
        quarters_key = ", ".join(quarters)
        so_what = _generate_transparency_so_what(ticker, quarters_key, scores_summary_text)
        if so_what:
            st.markdown("#### 📌 What This Means for Investors")
            for bullet in so_what:
                st.markdown(f"- {bullet}")
            st.markdown("")

    st.markdown("#### Per-Quarter Detail")

    for quarter in quarters:
        t = trans_map.get(quarter)
        c = conv_map.get(quarter)

        if not t and not c:
            continue

        t_score = t["score"] if t else None
        c_score = c["score"] if c else None

        t_unavailable = t and "unavailable" in t.get("reasoning", "").lower()
        c_unavailable = c and "unavailable" in c.get("reasoning", "").lower()

        with st.expander(f"**{fmt_quarter(quarter, stock_movements)}**", expanded=False):
            if data_sources.get(quarter, {}).get("transcript") == "missing":
                st.warning("⚠️ Transcript unavailable — scores are not available for this quarter.")
                continue

            # ---- Side-by-side gauges ----
            col1, col2 = st.columns(2)
            with col1:
                if t_score is not None and not t_unavailable:
                    fig_t = gauge_chart(t_score, title="Transparency Score", height=220)
                    st.plotly_chart(fig_t, width="stretch", key=f"gauge_trans_{quarter}")
                else:
                    st.metric("Transparency Score", "N/A")

            with col2:
                if c_score is not None and not c_unavailable:
                    fig_c = gauge_chart(c_score, title="Conviction Score", height=220)
                    st.plotly_chart(fig_c, width="stretch", key=f"gauge_conv_{quarter}")
                else:
                    st.metric("Conviction Score", "N/A")

            # ---- Transparency Metrics ----
            if t and not t_unavailable:
                st.markdown("**Transparency Metrics**")
                m1, m2, m3 = st.columns(3)
                m1.metric("Evasion Events", t.get("evasion_count", 0))
                m2.metric("Jargon Density", f"{t.get('jargon_density', 0)*100:.0f}%")
                m3.metric("Topic Pivots", t.get("pivot_count", 0))

            # ---- 3-column phrase breakdown: Hedging | Confident | Jargon ----
            hedging_phrases = c.get("hedging_phrases", []) if c and not c_unavailable else []
            confident_phrases = c.get("confident_phrases", []) if c and not c_unavailable else []
            jargon_phrases = t.get("jargon_phrases", []) if t and not t_unavailable else []

            c_excerpts = c.get("source_excerpts", []) if c else []
            t_excerpts = t.get("source_excerpts", []) if t else []

            if hedging_phrases or confident_phrases or jargon_phrases:
                st.markdown("---")
                st.markdown("**Language Signals**")
                col_hedge, col_conf, col_jarg = st.columns(3)

                with col_hedge:
                    _show_phrase_list(
                        "🔴", "Hedging Phrases",
                        hedging_phrases, c_excerpts,
                        ticker=ticker, quarter=quarter,
                        empty_caption="No hedging detected",
                        data_sources=data_sources,
                    )

                with col_conf:
                    _show_phrase_list(
                        "🟢", "Confident Phrases",
                        confident_phrases, c_excerpts,
                        ticker=ticker, quarter=quarter,
                        empty_caption="No strong commitments detected",
                        data_sources=data_sources,
                    )

                with col_jarg:
                    _show_phrase_list(
                        "🟠", "Jargon / Buzzwords",
                        jargon_phrases, t_excerpts,
                        ticker=ticker, quarter=quarter,
                        empty_caption="No significant jargon detected",
                        data_sources=data_sources,
                    )

            # ---- Analysis reasoning ----
            st.markdown("---")
            if t and not t_unavailable and t.get("reasoning"):
                st.markdown(f"**Transparency Analysis:** {t['reasoning']}")
            if c and not c_unavailable and c.get("reasoning"):
                st.markdown(f"**Conviction Analysis:** {c['reasoning']}")

        st.markdown("")
