"""Node 3 — analyze_guidance: Score management guidance accuracy per quarter."""
from __future__ import annotations

import logging
from typing import Dict, List

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

import tools.qdrant_client as qdrant
from schemas.models import AnalysisState, GuidanceItem, GuidanceScore, MetStatus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
llm_guidance = llm.with_structured_output(GuidanceScore)

# ---------------------------------------------------------------------------
# Profitability metric priority order (highest data reliability first)
# ---------------------------------------------------------------------------
PROFITABILITY_PRIORITY = ["net income", "operating income", "ebitda", "gross margin", "gross profit"]

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a financial analyst specializing in management guidance accuracy.

You will receive:
1. BENZINGA_GUIDANCE: Structured management guidance data from the Polygon/Benzinga guidance API
   for the PRIOR quarter — this contains management's official forward-looking EPS and revenue estimates.
   USE THESE FIGURES as the management_estimate for EPS and Revenue.
2. PRIOR_QUARTER_TRANSCRIPT: Prepared-remarks excerpts from the prior quarter's earnings call with
   any additional qualitative or non-EPS/revenue guidance (margins, capex, headcount, etc.)
3. BENZINGA_EARNINGS_ACTUALS: Structured actual vs estimated EPS/revenue from the Benzinga earnings API
   for the CURRENT quarter. Use actual_eps and actual_revenue as ground truth actuals.
4. CURRENT_QUARTER_FINANCIALS: Income statement and filing text for additional actuals (margins, net
   income, operating income, EBITDA, etc.)
5. ANALYST_ESTIMATES: Analyst consensus estimates.

═══════════════════════════════════════════════════════════════════
SCORING RULES — READ CAREFULLY
═══════════════════════════════════════════════════════════════════

STEP 1 — Identify TWO primary scored metrics:
  a) EPS (always included if data exists; is_scored = True)
  b) Revenue (always included if data exists; is_scored = True)
  ALL other metrics — gross margin, net income, operating income, EBITDA, capex, headcount,
  segment revenue, tax rate, share buybacks — are ALWAYS supplemental (is_scored = False).

STEP 2 — Score ONLY EPS and Revenue:
  - exceeded: actual > management estimate by more than 5%  →  metric_score = 100
  - met: actual within ±5% of management estimate          →  metric_score = 75
  - missed: actual < management estimate by more than 5%   →  metric_score = 0
  - unavailable: no data for comparison                    →  metric_score = 50 (excluded from avg)
  Both metrics have weight = 1.0 (equal weighting).
  overall_score = average(metric_score_eps, metric_score_revenue)
  If only one has data, use that metric's score alone.

STEP 3 — Supplemental metrics (is_scored = False):
  Extract all other metrics management guided on (gross margin, net income, operating income,
  EBITDA, capex, headcount, segment revenue, tax rate, share buybacks, etc.) and include them as
  supplemental items with is_scored = False. These do NOT affect the score.

STEP 4 — management_estimate field for EPS and Revenue:
  PREFER data from BENZINGA_GUIDANCE (structured API data). If Benzinga guidance shows
  estimated_eps_guidance, min_eps_guidance, max_eps_guidance, estimated_revenue_guidance,
  use those numbers as management_estimate.
  Fall back to transcript-extracted figures only if Benzinga guidance has no data.

Important: ONLY use data present in the provided text. Do NOT fabricate numbers.
If qualitative guidance is given (e.g., "double-digit growth"), convert to a range and compare."""

USER_PROMPT = """
BENZINGA_GUIDANCE (prior quarter management guidance for {quarter}):
{benzinga_guidance}

PRIOR_QUARTER_TRANSCRIPT (prepared remarks — qualitative and additional guidance):
{prior_transcript}

BENZINGA_EARNINGS_ACTUALS (current quarter {quarter} — actual vs estimated EPS/revenue):
{benzinga_actuals}

CURRENT_QUARTER_FINANCIALS (income statement, filing text for actuals):
{current_actuals}

ANALYST_ESTIMATES:
{analyst_estimates}

Quarter being scored: {quarter}

Identify all guidance items, score the three primary metrics with equal weight, and return a GuidanceScore."""


def _get_context(
    ticker: str,
    quarter: str,
    prior_quarter: str,
    raw_filings: Dict,
    raw_analyst: Dict,
) -> tuple[str, str, str, str, str]:
    """
    Retrieve context from Qdrant and raw state for guidance analysis.

    Returns:
      (benzinga_guidance, prior_transcript, benzinga_actuals, current_actuals, analyst_estimates)
    """
    # ------------------------------------------------------------------ #
    # 1. Benzinga guidance from prior quarter filing text
    #    (retrieve_data stores Benzinga guidance inside raw_filings[prior_quarter]["text"])
    # ------------------------------------------------------------------ #
    prior_filing = raw_filings.get(prior_quarter, {})
    prior_filing_text = prior_filing.get("text", "")
    benzinga_guidance = _extract_section(prior_filing_text, "=== Management Guidance —")
    if not benzinga_guidance:
        benzinga_guidance = "No structured Benzinga guidance data available for prior quarter."

    # ------------------------------------------------------------------ #
    # 2. Benzinga earnings actuals from current quarter analyst estimates
    #    (retrieve_data stores Benzinga earnings inside raw_analyst[quarter]["raw_text"])
    # ------------------------------------------------------------------ #
    current_analyst_data = raw_analyst.get(quarter, {})
    current_analyst_text = current_analyst_data.get("raw_text", "")
    benzinga_actuals = _extract_section(current_analyst_text, "=== Benzinga Earnings Estimates")
    if not benzinga_actuals:
        benzinga_actuals = "No structured Benzinga earnings actuals available for current quarter."

    # ------------------------------------------------------------------ #
    # 3. Prior quarter prepared remarks — qualitative guidance
    # ------------------------------------------------------------------ #
    prior_transcript_chunks = qdrant.similarity_search(
        "forward-looking guidance revenue EPS outlook growth targets next quarter",
        ticker=ticker,
        quarter=prior_quarter,
        doc_type="transcript",
        section="prepared_remarks",
        k=5,
    )
    if not prior_transcript_chunks:
        prior_transcript_chunks = qdrant.similarity_search(
            "guidance forecast outlook expectations next quarter",
            ticker=ticker,
            quarter=prior_quarter,
            k=5,
        )

    # ------------------------------------------------------------------ #
    # 4. Current quarter income statement / filing actuals
    # ------------------------------------------------------------------ #
    current_filing_chunks = qdrant.similarity_search(
        "revenue net income operating income EBITDA gross profit EPS earnings per share actual reported",
        ticker=ticker,
        quarter=quarter,
        section="financials",
        k=5,
    )
    if not current_filing_chunks:
        current_filing = raw_filings.get(quarter, {})
        current_filing_text = current_filing.get("text", "")
        current_filing_chunks = [current_filing_text[:3000]] if current_filing_text else []

    prior_transcript = "\n\n".join(filter(None, prior_transcript_chunks)) or "No transcript available."
    current_actuals = "\n\n".join(filter(None, current_filing_chunks)) or "No actuals data available."
    analyst_estimates = current_analyst_text or "No analyst estimates available."

    return benzinga_guidance, prior_transcript, benzinga_actuals, current_actuals, analyst_estimates


def _extract_section(text: str, header_prefix: str) -> str:
    """
    Extract a named section from a combined text block.
    Reads from header_prefix until the next '===' separator or end of text.
    """
    if not text or header_prefix not in text:
        return ""
    start = text.find(header_prefix)
    next_section = text.find("\n===", start + len(header_prefix))
    if next_section == -1:
        return text[start:].strip()
    return text[start:next_section].strip()


def _post_process_scores(guidance_score: GuidanceScore) -> GuidanceScore:
    """
    Post-process LLM output:
    1. Enforce is_scored logic — EPS + Revenue always scored; at most ONE profitability
       metric scored (highest priority with actual data).
    2. Recalculate overall score from primary metrics using equal weight.
    3. Set weight = 1.0 for all items.
    """
    items = guidance_score.items

    scored_eps: list[GuidanceItem] = []
    scored_revenue: list[GuidanceItem] = []
    scored_profitability: list[GuidanceItem] = []

    for item in items:
        name_lower = item.metric_name.lower()
        if item.is_scored:
            if any(kw in name_lower for kw in ["eps", "earnings per share"]):
                scored_eps.append(item)
            elif any(kw in name_lower for kw in ["revenue", "sales", "net sales"]):
                scored_revenue.append(item)
            else:
                scored_profitability.append(item)

    # Force ALL profitability metrics to not scored — only EPS + Revenue count
    for item in scored_profitability:
        item.is_scored = False

    # Safety pass: any remaining scored item that is not EPS or Revenue → not scored
    for item in items:
        if item.is_scored:
            name_lower = item.metric_name.lower()
            is_eps = any(kw in name_lower for kw in ["eps", "earnings per share"])
            is_revenue = any(kw in name_lower for kw in ["revenue", "sales", "net sales"])
            if not (is_eps or is_revenue):
                item.is_scored = False

    # Set weight = 1.0 for all items
    for item in items:
        item.weight = 1.0

    # Recalculate score from EPS + Revenue only
    status_scores = {
        MetStatus.exceeded: 100.0,
        MetStatus.met: 75.0,
        MetStatus.missed: 0.0,
        MetStatus.unavailable: None,   # excluded from average
    }
    scored_values: list[float] = []
    for item in items:
        if item.is_scored:
            v = status_scores.get(item.met_missed_exceeded)
            if v is not None:
                scored_values.append(v)

    if scored_values:
        guidance_score.score = round(sum(scored_values) / len(scored_values), 1)

    return guidance_score


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    quarters = state["quarters"]
    raw_filings = state.get("raw_filings", {})
    raw_transcripts = state.get("raw_transcripts", {})
    raw_analyst = state.get("raw_analyst_estimates", {})
    data_sources = state.get("data_sources", {})

    logger.info("=== NODE 3: analyze_guidance ===")
    guidance_scores: List[GuidanceScore] = []

    for i, quarter in enumerate(quarters):
        prior_quarter = quarters[i + 1] if i + 1 < len(quarters) else None
        logger.info("  Scoring %s (prior quarter: %s)", quarter, prior_quarter or "none")

        if prior_quarter is None:
            # Try the anchor quarter fetched by retrieve_data (one quarter before
            # the oldest in the analysis window).
            parts = quarter.split("_")
            q_num = int(parts[0].replace("Q", ""))
            year = int(parts[1])
            anchor = f"Q4_{year - 1}" if q_num == 1 else f"Q{q_num - 1}_{year}"

            if raw_filings.get(anchor, {}).get("text"):
                prior_quarter = anchor
                logger.info(
                    "    → Using anchor quarter %s (fetched as guidance reference)", anchor
                )
            else:
                logger.info("    → No prior quarter data available — defaulting score to 50")
                guidance_scores.append(
                    GuidanceScore(
                        quarter=quarter,
                        score=50.0,
                        items=[],
                        reasoning="No prior quarter data available — guidance accuracy cannot be assessed.",
                        source_excerpts=[],
                    )
                )
                continue

        transcript_missing = data_sources.get(prior_quarter, {}).get("transcript") == "missing"
        if transcript_missing:
            logger.warning(
                "    → Prior quarter transcript missing — proceeding with Benzinga structured data only"
            )

        benzinga_guidance, prior_transcript, benzinga_actuals, current_actuals, analyst_text = (
            _get_context(ticker, quarter, prior_quarter, raw_filings, raw_analyst)
        )
        logger.info(
            "    Context → bz_guidance: %d | prior_transcript: %d | bz_actuals: %d | actuals: %d | analyst: %d chars",
            len(benzinga_guidance), len(prior_transcript), len(benzinga_actuals),
            len(current_actuals), len(analyst_text),
        )

        user_msg = USER_PROMPT.format(
            quarter=quarter,
            benzinga_guidance=benzinga_guidance[:2000],
            prior_transcript=prior_transcript[:2500],
            benzinga_actuals=benzinga_actuals[:1500],
            current_actuals=current_actuals[:2500],
            analyst_estimates=analyst_text[:1500],
        )

        logger.info("    Calling GPT-4o-mini for guidance scoring...")
        try:
            result = llm_guidance.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            result = _post_process_scores(result)
            scored_count = sum(1 for it in result.items if it.is_scored)
            supp_count = len(result.items) - scored_count
            logger.info(
                "    → Score: %.1f/100 | Scored metrics: %d | Supplemental: %d",
                result.score, scored_count, supp_count,
            )
            guidance_scores.append(result)
        except Exception as e:
            logger.error("    → GPT-4o-mini call failed: %s", e)
            guidance_scores.append(
                GuidanceScore(
                    quarter=quarter,
                    score=50.0,
                    items=[],
                    reasoning=f"Analysis error: {str(e)}",
                    source_excerpts=[benzinga_guidance[:300]],
                )
            )

    return {
        "guidance_scores": guidance_scores,
        "status_message": "analyze_guidance",
    }


if __name__ == "__main__":
    import json
    state = {
        "ticker": "AAPL",
        "quarters": ["Q1_2024", "Q4_2023"],
        "raw_filings": {},
        "raw_transcripts": {"Q4_2023": "We expect revenue of approximately $90 billion next quarter."},
        "raw_analyst_estimates": {},
        "data_sources": {},
    }
    result = run(state)
    for gs in result["guidance_scores"]:
        print(json.dumps(gs.model_dump(), indent=2, default=str))
