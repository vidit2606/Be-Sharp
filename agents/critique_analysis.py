"""Node 10 — critique_analysis: Audit scores for consistency and data quality."""
from __future__ import annotations

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from schemas.models import AnalysisState, Critique, CritiqueNote, ReliabilityRating, Severity

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")


class _CritiqueOutput(BaseModel):
    notes: List[CritiqueNote] = Field(default_factory=list)
    overall_reliability: ReliabilityRating
    reliability_reasoning: str


llm_critique = llm.with_structured_output(_CritiqueOutput)

SYSTEM_PROMPT = """You are a critical analyst auditing the quality and consistency of a management credibility analysis.

Your job:
1. FLAG DATA GAPS: Any quarter with missing transcript, filings, or analyst data — flag as HIGH severity
2. FLAG INCONSISTENCIES: Identify contradictory scores:
   - High conviction (>75) + low guidance accuracy (<40) = "Overconfident management" → MEDIUM severity
   - High transparency (>75) + low guidance accuracy (<40) = "Transparent but inaccurate" → LOW severity
   - High credibility (>70) + large positive sentiment gap (≥0.75) = "Potential market/media skepticism" → MEDIUM severity
3. FLAG FABRICATION RISK: If source_excerpts are empty but scores are non-zero → HIGH severity
4. OVERALL RELIABILITY:
   - high: All quarters have transcripts, no major inconsistencies
   - medium: Some quarters missing data or minor inconsistencies
   - low: Most quarters missing data or significant inconsistencies

Provide specific, actionable critique notes per quarter.
Do NOT invent problems that are not present in the data."""

USER_PROMPT = """ANALYSIS SUMMARY:

{analysis_summary}

DATA AVAILABILITY:
{data_sources_summary}

Audit this analysis for quality, consistency, and reliability."""


def _build_analysis_summary(state: AnalysisState) -> str:
    lines = []
    quarters = state.get("quarters", [])
    guidance_map = {g.quarter: g for g in state.get("guidance_scores", [])}
    transparency_map = {t.quarter: t for t in state.get("transparency_scores", [])}
    conviction_map = {c.quarter: c for c in state.get("conviction_scores", [])}
    credibility_map = {c.quarter: c for c in state.get("credibility_scores", [])}
    sentiment_map = {s.quarter: s for s in state.get("sentiment_analyses", [])}

    for q in quarters:
        g = guidance_map.get(q)
        t = transparency_map.get(q)
        c = conviction_map.get(q)
        cr = credibility_map.get(q)
        s = sentiment_map.get(q)

        g_excerpts = len(g.source_excerpts) if g else 0
        t_excerpts = len(t.source_excerpts) if t else 0
        c_excerpts = len(c.source_excerpts) if c else 0

        lines.append(
            f"\n[{q}]\n"
            f"  Guidance: {f'{g.score:.0f}/100' if g is not None else 'N/A'} (excerpts: {g_excerpts})\n"
            f"  Transparency: {f'{t.score:.0f}/100' if t is not None else 'N/A'} (excerpts: {t_excerpts})\n"
            f"  Conviction: {f'{c.score:.0f}/100' if c is not None else 'N/A'} (excerpts: {c_excerpts})\n"
            f"  Credibility: {f'{cr.weighted_score:.0f}/100' if cr is not None else 'N/A'}\n"
            f"  Sentiment gap: {s.gap if s and s.gap is not None else 'N/A'}"
        )

    return "\n".join(lines)


def _build_data_sources_summary(data_sources: Dict) -> str:
    lines = []
    for quarter, sources in data_sources.items():
        line_parts = [f"[{quarter}]"]
        for doc_type, status in sources.items():
            line_parts.append(f"{doc_type}={status}")
        lines.append(" | ".join(line_parts))
    return "\n".join(lines) or "No data source information available."


def run(state: AnalysisState) -> Dict:
    logger.info("=== NODE 10: critique_analysis ===")
    analysis_summary = _build_analysis_summary(state)
    data_sources_summary = _build_data_sources_summary(state.get("data_sources", {}))

    # Programmatic rule-based checks (in addition to LLM critique)
    rule_based_notes: List[CritiqueNote] = []
    quarters = state.get("quarters", [])
    data_sources = state.get("data_sources", {})
    guidance_map = {g.quarter: g for g in state.get("guidance_scores", [])}
    conviction_map = {c.quarter: c for c in state.get("conviction_scores", [])}
    sentiment_map = {s.quarter: s for s in state.get("sentiment_analyses", [])}

    for q in quarters:
        sources = data_sources.get(q, {})
        if sources.get("transcript") == "missing":
            rule_based_notes.append(CritiqueNote(
                quarter=q,
                issue="Transcript unavailable — transparency, conviction, and sentiment scores are estimated or omitted.",
                severity=Severity.high,
            ))
        if sources.get("10-Q") == "missing" and sources.get("10-K") == "missing":
            rule_based_notes.append(CritiqueNote(
                quarter=q,
                issue="No 10-K or 10-Q filing retrieved — guidance accuracy scores may be unreliable.",
                severity=Severity.high,
            ))

        g = guidance_map.get(q)
        c = conviction_map.get(q)
        s = sentiment_map.get(q)

        if g and c and g.score < 40 and c.score > 75:
            rule_based_notes.append(CritiqueNote(
                quarter=q,
                issue=f"High conviction ({c.score:.0f}) but low guidance accuracy ({g.score:.0f}) — management appears overconfident.",
                severity=Severity.medium,
            ))

        if s and s.gap is not None and s.gap >= 0.75:
            rule_based_notes.append(CritiqueNote(
                quarter=q,
                issue=f"Large positive sentiment gap ({s.gap:.2f}) — management significantly more bullish than market/media coverage. High overconfidence risk.",
                severity=Severity.medium,
            ))

    logger.info("  Rule-based critique notes: %d", len(rule_based_notes))
    for note in rule_based_notes:
        logger.info("    [%s] %s: %s", note.severity.value.upper(), note.quarter, note.issue[:80])

    logger.info("  Calling GPT-4o for LLM critique...")
    try:
        result = llm_critique.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_PROMPT.format(
                analysis_summary=analysis_summary,
                data_sources_summary=data_sources_summary,
            )),
        ])
        all_notes = rule_based_notes + result.notes
        logger.info("  → LLM added %d notes | Total: %d | Reliability: %s",
                    len(result.notes), len(all_notes), result.overall_reliability.value)
        return {
            "critique": Critique(
                notes=all_notes,
                overall_reliability=result.overall_reliability,
            ),
            "status_message": "critique_analysis",
        }
    except Exception as e:
        logger.error("  → GPT-4o critique call failed: %s", e)
        return {
            "critique": Critique(
                notes=rule_based_notes,
                overall_reliability=ReliabilityRating.medium,
            ),
            "status_message": "critique_analysis",
        }


if __name__ == "__main__":
    state = {
        "quarters": ["Q1_2024"],
        "guidance_scores": [],
        "transparency_scores": [],
        "conviction_scores": [],
        "credibility_scores": [],
        "sentiment_analyses": [],
        "data_sources": {"Q1_2024": {"transcript": "missing", "10-Q": "edgar"}},
    }
    result = run(state)
    print(result["critique"].model_dump())
