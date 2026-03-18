"""Financials tab — guidance vs actuals per quarter with color coding."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from ui.charts import score_color

MET_COLORS = {
    "exceeded": "🟢",
    "met": "🟡",
    "missed": "🔴",
    "unavailable": "⚪",
}


def _badge(score: float) -> str:
    if score >= 75:
        return f"🟢 {score:.0f}/100"
    if score >= 50:
        return f"🟡 {score:.0f}/100"
    return f"🔴 {score:.0f}/100"


def _status_icon(status: str) -> str:
    return MET_COLORS.get(status, "⚪")


def _fmt_eps(value: Optional[str]) -> str:
    """Format EPS values to 2 decimal places when possible."""
    if not value or value == "N/A":
        return value or "N/A"
    # Strip currency signs and extract number
    cleaned = re.sub(r"[^0-9.\-]", "", str(value))
    try:
        num = float(cleaned)
        # Re-apply currency sign if original had it
        prefix = "$" if str(value).strip().startswith("$") else ""
        return f"{prefix}{num:.2f}"
    except (ValueError, TypeError):
        return str(value)


def _build_scored_row(item: Dict) -> Dict:
    """Build a table row for a primary scored metric (EPS or Revenue)."""
    status_icon = _status_icon(item.get("met_missed_exceeded", "unavailable"))
    metric = item.get("metric_name", "N/A")
    actual = item.get("actual_result") or "N/A"
    # Format EPS to 2dp
    if "eps" in metric.lower():
        actual = _fmt_eps(actual)
    return {
        "Metric": metric,
        "Mgmt Estimate": item.get("management_estimate") or "N/A",
        "Analyst Consensus": item.get("analyst_consensus") or "N/A",
        "Actual Result": actual,
        "Status": f"{status_icon} {item.get('met_missed_exceeded', 'unavailable').capitalize()}",
    }


def _source_links(ticker: str, quarter: str, data_sources: Dict) -> str:
    q_num = int(quarter.split("_")[0].replace("Q", ""))
    t = ticker.upper()

    sources_used = data_sources.get(quarter, {})
    filing_src    = sources_used.get("10-Q", "")
    analyst_src   = sources_used.get("analyst_estimates", "")
    transcript_src = sources_used.get("transcript", "missing")
    transcript_url = sources_used.get("transcript_url", "")
    sec_filing_url = sources_used.get("sec_filing_url", "")

    links = []

    # SEC 10-Q / 10-K — prefer direct filing index URL
    if filing_src and filing_src != "missing":
        form_type = "10-K" if q_num == 4 else "10-Q"
        if sec_filing_url:
            links.append(f"[📋 SEC {form_type} Filing]({sec_filing_url})")
        else:
            links.append(
                f"[📋 SEC {form_type}](https://www.sec.gov/cgi-bin/browse-edgar"
                f"?action=getcompany&CIK={t}&type={form_type}&dateb=&owner=include&count=10)"
            )

    # Benzinga analyst estimates
    if "benzinga" in analyst_src:
        links.append(f"[📊 Benzinga Earnings](https://www.benzinga.com/quote/{t}/earnings)")

    # Earnings transcript — use actual source URL from Tavily, or Seeking Alpha fallback
    if transcript_src not in ("missing", ""):
        if transcript_url:
            links.append(f"[🎙️ Earnings Transcript]({transcript_url})")
        else:
            links.append(
                f"[🎙️ Earnings Transcript](https://seekingalpha.com/symbol/{t}/earnings)"
            )

    # Yahoo Finance financials
    if "polygon" in filing_src or "yfinance" in filing_src:
        links.append(
            f"[📈 Yahoo Finance Financials](https://finance.yahoo.com/quote/{t}/financials/)"
        )

    return " · ".join(links)


@st.cache_data(ttl=3600)
def _generate_financials_so_what(
    ticker: str,
    quarters_key: str,
    guidance_summary: str,
) -> List[str]:
    """Generate holistic 'What This Means for Investors' bullets across all quarters."""
    try:
        from langchain.chat_models import init_chat_model
        from langchain_core.messages import HumanMessage, SystemMessage
        from pydantic import BaseModel, Field

        class _FinancialsInsights(BaseModel):
            bullets: List[str] = Field(
                description="3-5 Axios-style 'so what' bullets for retail investors"
            )

        llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
        llm_insights = llm.with_structured_output(_FinancialsInsights)

        system = """You are a financial analyst writing plain-English takeaways for retail investors.
Write in Axios bullet style: **Bold lead (the key point).** One follow-up sentence with specific evidence.
Be direct. No jargon. Tell investors what to DO with this information.
Focus on PATTERNS across quarters — not single-quarter trivia."""

        user = f"""COMPANY: {ticker}
QUARTERS: {quarters_key}

GUIDANCE ACCURACY DATA:
{guidance_summary}

Generate 3-5 holistic 'What This Means for Investors' bullets about the OVERALL pattern of guidance accuracy.
Look for: consistent beats/misses, improving/deteriorating accuracy, sandbagging patterns, structural issues."""

        result = llm_insights.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return result.bullets
    except Exception:
        return []


@st.cache_data(ttl=3600)
def _get_miss_explanation(ticker: str, quarter: str, metric: str) -> Optional[str]:
    """Search Tavily for why a metric was missed in a specific quarter."""
    try:
        import tools.tavily_client as tavily
        # Build a targeted search query
        q_display = quarter.replace("_", " ")
        query = f"{ticker} {q_display} {metric} miss earnings reason why"
        results = tavily.search(query, max_results=2)
        if not results:
            return None
        # Return best snippet with source URL
        for r in results:
            content = r.get("content", "").strip()
            url = r.get("url", "")
            if content and len(content) > 30:
                snippet = content[:200].rstrip()
                if url:
                    domain = url.split("/")[2].replace("www.", "")
                    return f"*{snippet}...* ([{domain}]({url}))"
                return f"*{snippet}...*"
        return None
    except Exception:
        return None


def render(results: Dict[str, Any]) -> None:
    from ui.quarter_utils import fmt_quarter
    ticker = results.get("ticker", "")
    quarters = results.get("quarters", [])
    guidance_scores = results.get("guidance_scores", [])
    data_sources = results.get("data_sources", {})
    stock_movements = results.get("stock_movements", [])

    guidance_map = {g["quarter"]: g for g in guidance_scores}

    if not guidance_scores:
        st.info("No guidance analysis data available.")
        return

    st.markdown("### Guidance Accuracy — Estimates vs Actuals")
    st.caption(
        "🟢 Exceeded (>5% above estimate) · 🟡 Met (within 5%) · "
        "🔴 Missed (>5% below estimate) · ⚪ Unavailable  \n"
        "_Score = average of EPS and Revenue guidance accuracy. "
        "🟢 ≥75 · 🟡 50–74 · 🔴 <50_"
    )

    # ── Summary table across all quarters ──────────────────────────────────
    summary_rows = []
    for q in quarters:
        g = guidance_map.get(q)
        if not g:
            continue
        score = g["score"]
        items = g.get("items", [])
        scored = [it for it in items if it.get("is_scored", True)]
        eps_item = next((it for it in scored if "eps" in it.get("metric_name", "").lower()), None)
        rev_item = next((it for it in scored if any(kw in it.get("metric_name", "").lower()
                         for kw in ["revenue", "sales"])), None)
        summary_rows.append({
            "Quarter": fmt_quarter(q, stock_movements),
            "_quarter_raw": q,
            "Score": _badge(score),
            "Revenue": (
                f"{_status_icon(rev_item['met_missed_exceeded'])} {rev_item['met_missed_exceeded'].capitalize()}"
                if rev_item else "⚪ N/A"
            ),
            "EPS": (
                f"{_status_icon(eps_item['met_missed_exceeded'])} {eps_item['met_missed_exceeded'].capitalize()}"
                if eps_item else "⚪ N/A"
            ),
        })

    if summary_rows:
        st.markdown("#### Summary")
        df_summary = pd.DataFrame(summary_rows).drop(columns=["_quarter_raw"])
        st.dataframe(
            df_summary,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Quarter": st.column_config.TextColumn("Quarter", width="large"),
                "Score": st.column_config.TextColumn("Score", width="medium"),
                "Revenue": st.column_config.TextColumn("Revenue", width="medium"),
                "EPS": st.column_config.TextColumn("EPS", width="medium"),
            },
        )
        st.markdown("")

        # ── Holistic So What bullets ──────────────────────────────────────
        guidance_summary_text = "\n".join(
            f"- {g['quarter']}: score {g['score']:.0f}/100 — {g.get('reasoning', '')[:200]}"
            for g in guidance_scores
        )
        quarters_key = ", ".join(quarters)
        so_what = _generate_financials_so_what(ticker, quarters_key, guidance_summary_text)
        if so_what:
            st.markdown("#### 📌 What This Means for Investors")
            for bullet in so_what:
                st.markdown(f"- {bullet}")
            st.markdown("")

    st.markdown("#### Per-Quarter Detail")

    for quarter in quarters:
        g = guidance_map.get(quarter)
        if not g:
            continue

        transcript_missing = data_sources.get(quarter, {}).get("transcript") == "missing"
        score = g["score"]
        reasoning = g.get("reasoning", "")
        no_prior_quarter = "No prior quarter" in reasoning

        with st.expander(
            f"**{fmt_quarter(quarter, stock_movements)}** — Guidance Score: {_badge(score)}", expanded=False
        ):
            if transcript_missing and not no_prior_quarter:
                st.info(
                    "ℹ️ Transcript unavailable — scored using Benzinga & SEC structured data only."
                )

            items = g.get("items", [])

            # Split: EPS + Revenue (scored) vs everything else (supplemental)
            scored_items = [it for it in items if it.get("is_scored", True)]
            supplemental_items = [it for it in items if not it.get("is_scored", True)]

            # --- Primary scored metrics table (Revenue first, then EPS) ---
            if scored_items:
                # Sort: revenue first, then eps
                def _sort_key(it):
                    n = it.get("metric_name", "").lower()
                    if any(kw in n for kw in ["revenue", "sales"]):
                        return 0
                    if "eps" in n:
                        return 1
                    return 2
                scored_items = sorted(scored_items, key=_sort_key)

                st.markdown("**📊 Scored Metrics** *(Revenue · EPS)*")
                rows = [_build_scored_row(it) for it in scored_items]
                df = pd.DataFrame(rows)
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Status": st.column_config.TextColumn("Status", width="medium"),
                        "Metric": st.column_config.TextColumn("Metric", width="medium"),
                        "Mgmt Estimate": st.column_config.TextColumn("Mgmt Estimate", width="medium"),
                        "Analyst Consensus": st.column_config.TextColumn("Analyst Consensus", width="medium"),
                        "Actual Result": st.column_config.TextColumn("Actual Result", width="medium"),
                    },
                )

                # Miss explanations — only for missed metrics
                missed_items = [
                    it for it in scored_items
                    if it.get("met_missed_exceeded") == "missed"
                ]
                if missed_items:
                    for it in missed_items:
                        metric_name = it.get("metric_name", "")
                        explanation = _get_miss_explanation(ticker, quarter, metric_name)
                        if explanation:
                            st.markdown(f"**Why {metric_name} missed:** {explanation}")

            else:
                st.info("No EPS or Revenue guidance data available for this quarter.")

            # --- Analysis / reasoning ---
            if g.get("reasoning"):
                st.markdown(f"**Analysis:** {g['reasoning']}")

            # --- More: supplemental metrics (gross margin, net income, etc.) ---
            if supplemental_items:
                with st.expander("📋 More — Margins & Other Guided Metrics", expanded=False):
                    st.caption(
                        "These metrics were guided by management but are not included in the guidance score."
                    )
                    for it in supplemental_items:
                        status_icon = _status_icon(it.get("met_missed_exceeded", "unavailable"))
                        status_label = it.get("met_missed_exceeded", "unavailable").capitalize()
                        mgmt_est = it.get("management_estimate") or "N/A"
                        actual = it.get("actual_result") or "N/A"
                        explanation = it.get("explanation", "")
                        st.markdown(
                            f"**{it.get('metric_name', 'N/A')}** — "
                            f"Guided: `{mgmt_est}` → Actual: `{actual}` "
                            f"{status_icon} {status_label}"
                        )
                        if explanation:
                            st.caption(explanation)

            # --- Source links ---
            links_md = _source_links(ticker, quarter, data_sources)
            if links_md:
                st.markdown(
                    f"<small>**Sources:** {links_md}</small>",
                    unsafe_allow_html=True,
                )

        st.markdown("")
