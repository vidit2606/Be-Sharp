"""Node 6 — compute_credibility: Weighted composite score per quarter."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

from schemas.models import (
    AnalysisState,
    ConvictionScore,
    CredibilityScore,
    GuidanceScore,
    TransparencyScore,
)

# ---------------------------------------------------------------------------
# Configurable weight constants
# B# BeyondNumbers credibility formula: Guidance 50% · Transparency 25% · Conviction 25%
# ---------------------------------------------------------------------------
WEIGHT_GUIDANCE = 0.50
WEIGHT_TRANSPARENCY = 0.25
WEIGHT_CONVICTION = 0.25

assert WEIGHT_GUIDANCE >= 0.50, "Guidance weight must be at least 50%"
assert abs(WEIGHT_GUIDANCE + WEIGHT_TRANSPARENCY + WEIGHT_CONVICTION - 1.0) < 1e-6


def _weighted_score(
    guidance: Optional[float],
    transparency: Optional[float],
    conviction: Optional[float],
) -> tuple[float, str]:
    """
    Calculate weighted credibility score.
    If a component is missing (None), redistribute its weight proportionally.
    Returns (score, reasoning_note).
    """
    components = {
        "guidance": (guidance, WEIGHT_GUIDANCE),
        "transparency": (transparency, WEIGHT_TRANSPARENCY),
        "conviction": (conviction, WEIGHT_CONVICTION),
    }

    available = {k: (v, w) for k, (v, w) in components.items() if v is not None}
    missing = [k for k, (v, _) in components.items() if v is None]

    if not available:
        return 50.0, "No component scores available — defaulting to 50."

    # Redistribute weights from missing components
    total_available_weight = sum(w for _, w in available.values())
    score = sum(v * (w / total_available_weight) for _, (v, w) in available.items())

    notes = []
    if missing:
        notes.append(f"Missing components (transcript unavailable): {', '.join(missing)}. "
                     f"Weights redistributed proportionally among available scores.")

    return round(score, 2), " ".join(notes) if notes else ""


def run(state: AnalysisState) -> Dict:
    quarters = state["quarters"]
    guidance_scores: List[GuidanceScore] = state.get("guidance_scores", [])
    transparency_scores: List[TransparencyScore] = state.get("transparency_scores", [])
    conviction_scores: List[ConvictionScore] = state.get("conviction_scores", [])

    logger.info("=== NODE 6: compute_credibility ===")

    # Index by quarter for fast lookup
    guidance_map = {g.quarter: g for g in guidance_scores}
    transparency_map = {t.quarter: t for t in transparency_scores}
    conviction_map = {c.quarter: c for c in conviction_scores}

    credibility_scores: List[CredibilityScore] = []

    for quarter in quarters:
        g = guidance_map.get(quarter)
        t = transparency_map.get(quarter)
        c = conviction_map.get(quarter)

        g_score = g.score if g is not None else None
        t_score = t.score if t is not None else None
        c_score = c.score if c is not None else None

        # If transcript unavailable, transparency and conviction are None
        if t and t.reasoning and "unavailable" in t.reasoning.lower():
            t_score = None
        if c and c.reasoning and "unavailable" in c.reasoning.lower():
            c_score = None

        weighted, weight_note = _weighted_score(g_score, t_score, c_score)
        logger.info("  %s → guidance: %s | transparency: %s | conviction: %s | weighted: %.1f",
                    quarter,
                    f"{g_score:.1f}" if g_score is not None else "N/A",
                    f"{t_score:.1f}" if t_score is not None else "N/A",
                    f"{c_score:.1f}" if c_score is not None else "N/A",
                    weighted)

        reasoning_parts = [
            f"Guidance: {g_score:.1f}/100 (weight {WEIGHT_GUIDANCE*100:.0f}%)" if g_score is not None else "Guidance: N/A",
            f"Transparency: {t_score:.1f}/100 (weight {WEIGHT_TRANSPARENCY*100:.0f}%)" if t_score is not None else "Transparency: N/A",
            f"Conviction: {c_score:.1f}/100 (weight {WEIGHT_CONVICTION*100:.0f}%)" if c_score is not None else "Conviction: N/A",
            f"→ Weighted score: {weighted:.1f}/100.",
        ]
        if weight_note:
            reasoning_parts.append(weight_note)

        credibility_scores.append(
            CredibilityScore(
                quarter=quarter,
                guidance_score=g_score or 0.0,
                transparency_score=t_score,
                conviction_score=c_score,
                weighted_score=weighted,
                reasoning=" | ".join(reasoning_parts),
            )
        )

    return {
        "credibility_scores": credibility_scores,
        "status_message": "compute_credibility",
    }


if __name__ == "__main__":
    state = {
        "quarters": ["Q1_2024"],
        "guidance_scores": [GuidanceScore(quarter="Q1_2024", score=80, items=[], reasoning="Good", source_excerpts=[])],
        "transparency_scores": [TransparencyScore(quarter="Q1_2024", score=70, evasion_count=2, jargon_density=0.2, pivot_count=1, reasoning="OK", source_excerpts=[])],
        "conviction_scores": [ConvictionScore(quarter="Q1_2024", score=65, hedging_phrases=[], confident_phrases=[], reasoning="Moderate", source_excerpts=[])],
    }
    result = run(state)
    for cs in result["credibility_scores"]:
        print(cs.model_dump())
