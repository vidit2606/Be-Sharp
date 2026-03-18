"""Node 5 — analyze_conviction: Score management conviction per quarter."""
from __future__ import annotations

import logging
from typing import Dict, List

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

import tools.qdrant_client as qdrant
from schemas.models import AnalysisState, ConvictionScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Conviction signal constants
# ---------------------------------------------------------------------------
LOW_CONVICTION_PHRASES = [
    # Classic hedging
    "we hope", "we believe", "potentially", "may", "could", "might",
    "if conditions allow", "subject to", "depending on", "we'll see",
    "hard to say", "uncertain", "we expect approximately", "roughly",
    "in the ballpark", "we're targeting", "we're aiming",
    # Soft qualifiers
    "we anticipate", "we think", "it's possible", "there's a chance",
    "we'll monitor", "we'll evaluate", "we'll reassess", "pending",
    "assuming no major", "barring any", "absent any", "assuming normal",
    "approximately", "in the range of", "we're cautiously optimistic",
    "we remain watchful", "we'll see how it plays out",
    "to the extent", "provided that", "contingent on",
    "if market conditions", "we hope to", "we're working towards",
    "we intend to", "we plan to", "we expect to see",
    # Conditional stacking
    "assuming continued", "if demand holds", "if the macro environment",
    "we're not in a position to commit", "it's too early to say",
    "it remains to be seen", "we're cautious about", "we're mindful of",
    "we have to wait and see", "there's some uncertainty",
]

HIGH_CONVICTION_PHRASES = [
    # Strong commitments
    "we will", "we are on track", "we are confident", "we are committed",
    "we expect to deliver", "we are reiterating", "we are raising guidance",
    "i am confident", "we have visibility", "we can confirm", "we are guiding",
    # Raised/beat signals
    "we are raising our outlook", "we are increasing guidance",
    "we exceeded", "we delivered", "we are maintaining",
    "we are accelerating", "we have strong conviction",
    "we are committed to delivering", "the numbers will be",
    "we are on pace", "we are ahead of schedule", "we achieved",
    # Specific contracts / line of sight
    "we have line of sight", "we have contracted", "we have signed",
    "we have secured", "we have closed", "we have booked",
    "we have a signed agreement", "we have visibility through",
    # Emphatic language
    "definitively", "without question", "unequivocally",
    "i am certain", "absolutely", "firmly committed",
    "we will not waver", "no doubt", "we stand behind",
    "i can tell you with certainty", "we are laser focused",
]

WIDE_RANGE_THRESHOLD = 0.10  # ranges wider than 10% of midpoint signal low conviction

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
llm_conviction = llm.with_structured_output(ConvictionScore)

SYSTEM_PROMPT = f"""You are a financial analyst evaluating the conviction of management's forward-looking statements.

Conviction measures how definitively and confidently management commits to its guidance vs. hedging.

Score from 0 (extremely hedged/uncertain) to 100 (extremely confident/committed).

LOW CONVICTION signals (reduce score):
Hedging phrases: {LOW_CONVICTION_PHRASES}
- Guidance ranges wider than 10% of the midpoint (e.g., "$90-110M" when midpoint is $100M)
- Frequent qualifier stacking (multiple hedges on one statement)
- Conditional language ("if", "assuming", "provided that")
- Vague timeframes ("sometime next year", "eventually")

HIGH CONVICTION signals (increase score):
Confident phrases: {HIGH_CONVICTION_PHRASES}
- Specific numeric commitments without wide ranges
- Reiterated or raised prior guidance
- Named specific timelines and milestones
- Willingness to commit to outcomes despite analyst pushback

Start at 60 as baseline. For each detected hedging phrase: -3. For each confident phrase: +4.
Wide guidance range: -10. Raised guidance: +15. Reiterated guidance: +8.
Clamp to 0-100.

List ALL detected phrases from the text — do not fabricate phrases.
ONLY use the provided source text."""

USER_PROMPT = """TRANSCRIPT EXCERPTS (prepared remarks and Q&A):
{context}

Quarter: {quarter}

Analyze management conviction and produce a ConvictionScore."""


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    quarters = state["quarters"]
    data_sources = state.get("data_sources", {})

    logger.info("=== NODE 5: analyze_conviction ===")
    conviction_scores: List[ConvictionScore] = []

    for quarter in quarters:
        logger.info("  Scoring conviction for %s", quarter)
        if data_sources.get(quarter, {}).get("transcript") == "missing":
            logger.warning("    → Transcript missing — setting neutral score (50)")
            conviction_scores.append(
                ConvictionScore(
                    quarter=quarter,
                    score=50.0,
                    hedging_phrases=[],
                    confident_phrases=[],
                    reasoning="Transcript unavailable — score set to neutral (50/100). Conviction language analysis requires earnings call content.",
                    source_excerpts=[],
                )
            )
            continue

        # Retrieve both prepared remarks and Q&A
        prepared_chunks = qdrant.similarity_search(
            "guidance outlook forecast revenue earnings we will we expect",
            ticker=ticker,
            quarter=quarter,
            doc_type="transcript",
            section="prepared_remarks",
            k=6,
        )
        qa_chunks = qdrant.similarity_search(
            "management response commitment guidance conviction",
            ticker=ticker,
            quarter=quarter,
            doc_type="transcript",
            section="qa",
            k=4,
        )
        all_chunks = list(filter(None, prepared_chunks + qa_chunks))
        logger.info("    Chunks retrieved → prepared: %d | qa: %d | total: %d",
                    len(prepared_chunks), len(qa_chunks), len(all_chunks))

        if not all_chunks:
            logger.warning("    → No transcript chunks found — scoring 50")
            conviction_scores.append(
                ConvictionScore(
                    quarter=quarter,
                    score=50.0,
                    hedging_phrases=[],
                    confident_phrases=[],
                    reasoning="Insufficient transcript content for conviction analysis.",
                    source_excerpts=[],
                )
            )
            continue

        context = "\n\n---\n\n".join(all_chunks)

        logger.info("    Calling GPT-4o for conviction scoring...")
        try:
            result = llm_conviction.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=USER_PROMPT.format(context=context[:6000], quarter=quarter)),
            ])
            logger.info("    → Conviction score: %.1f/100 | Hedging phrases: %d | Confident phrases: %d",
                        result.score, len(result.hedging_phrases), len(result.confident_phrases))
            conviction_scores.append(result)
        except Exception as e:
            logger.error("    → GPT-4o call failed: %s", e)
            conviction_scores.append(
                ConvictionScore(
                    quarter=quarter,
                    score=50.0,
                    hedging_phrases=[],
                    confident_phrases=[],
                    reasoning=f"Analysis error: {str(e)}",
                    source_excerpts=all_chunks[:2],
                )
            )

    return {
        "conviction_scores": conviction_scores,
        "status_message": "analyze_conviction",
    }


if __name__ == "__main__":
    state = {
        "ticker": "AAPL",
        "quarters": ["Q1_2024"],
        "data_sources": {"Q1_2024": {"transcript": "tavily"}},
    }
    result = run(state)
    for cs in result["conviction_scores"]:
        print(cs.model_dump())
