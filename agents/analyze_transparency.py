"""Node 4 — analyze_transparency: Score Q&A transparency per quarter."""
from __future__ import annotations

import logging
from typing import Dict, List

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

import tools.qdrant_client as qdrant
from schemas.models import AnalysisState, TransparencyScore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Scoring rubric constants
# ---------------------------------------------------------------------------
EVASION_KEYWORDS = [
    # Direct refusals
    "we cannot comment", "i can't speak to that", "we don't disclose",
    "as previously disclosed", "i'd rather not", "we'll cross that bridge",
    "we're not in a position", "per our policy", "we'll take that offline",
    # Deferral / delay tactics
    "we'll provide more color", "i'll defer to", "we're not prepared to",
    "that's not something we share", "outside our guidance", "we don't give that level of detail",
    "we'll address that in a future quarter", "it's premature to comment",
    "we're evaluating our options", "as we've said before",
    "i don't want to get ahead of ourselves", "we'll update you when appropriate",
    "we're not going to get into specifics", "i don't want to speculate",
    "we'll come back to you on that", "we prefer not to comment on",
]

JARGON_TERMS = [
    # Legal / SEC boilerplate
    "pursuant to", "notwithstanding", "herein", "materially", "indemnification",
    "covenant", "encumbrance", "fiduciary", "promissory", "securities act",
    "forward-looking statements", "safe harbor", "non-gaap", "adjusted ebitda",
    # Finance buzzwords
    "synergies", "accretive", "dilutive", "run rate", "exit rate",
    "through the cycle", "normalized", "organic growth", "cost of capital",
    "return on invested capital", "net revenue retention", "unit economics",
    "total addressable market", "gross margin expansion", "operating leverage",
    "capital allocation framework", "free cash flow conversion",
    # Corporate-speak / buzzwords
    "go-to-market", "paradigm shift", "mission-critical", "scalable", "bandwidth",
    "leverage the platform", "double-click", "move the needle", "unpack",
    "headwinds", "tailwinds", "bifurcated", "disproportionate", "transitory",
    "strategically positioned", "operational excellence", "best-in-class",
    "ecosystem", "value-add", "cross-functional", "right-size", "monetize",
    "cadence", "north star", "learnings", "impact", "democratize",
]

REWARD_PATTERNS = [
    # Direct transparency signals
    "i want to be transparent", "to be clear", "let me be direct",
    "i'll be candid", "honestly", "frankly",
    # Forthcoming disclosures
    "i should mention", "i want to flag", "to be straightforward",
    "let me be specific", "i acknowledge", "we fell short",
    "we take responsibility", "we made a mistake", "to give you the full picture",
    "in the interest of clarity", "let me address that directly",
    "i'll give you the exact number", "full transparency", "to be completely honest",
]

# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
llm = init_chat_model("gpt-4o-mini", temperature=0, model_provider="openai")
llm_transparency = llm.with_structured_output(TransparencyScore)

SYSTEM_PROMPT = """You are a financial communication analyst evaluating management transparency during earnings call Q&A sessions.

Score management transparency from 0 to 100 based on this rubric:

PENALIZE (reduce score):
- Non-answers: responding to a question with a redirect to another topic (-5 each)
- Topic pivots: answering a different question than asked (-5 each)
- Legal boilerplate: phrases like "we cannot comment", "as previously disclosed", "per our policy" (-3 each)
- High jargon density: excessive financial/legal jargon instead of plain language (-up to 20 points)
- Vague redirects: "we'll provide more color next quarter" without substance (-3 each)
- List of sample evasion phrases = {EVASION_KEYWORDS}
- List of sample Jargon/boilerplate phrases =  {JARGON_TERMS}

REWARD (increase score):
- Direct numeric responses to numeric questions (+5 each)
- Unprompted negative disclosures: volunteering bad news not asked about (+10 each)
- Specific forward commitments with timeframes (+5 each)
- Admitting uncertainty clearly rather than deflecting (+5)
- Plain language explanations of complex topics (+3 each)
- List of sample phrases = {REWARD_PATTERNS}

Start at 75 as baseline, apply adjustments, clamp to 0-100.

Count: evasion_count (non-answers + pivots), jargon_density (ratio 0-1), pivot_count.
List: jargon_phrases = ALL jargon/boilerplate/buzzword phrases found verbatim in the text
      (Sample Jargon phrases =  {JARGON_TERMS}.)
      Include financial jargon, corporate buzzwords, and legal boilerplate — exact phrases as they appear.

ONLY use text from the provided Q&A excerpts. Do NOT fabricate examples."""

USER_PROMPT = """Q&A TRANSCRIPT EXCERPTS:
{qa_context}

Quarter: {quarter}

Evaluate the transparency of management's Q&A responses and produce a TransparencyScore."""


def run(state: AnalysisState) -> Dict:
    ticker = state["ticker"]
    quarters = state["quarters"]
    raw_transcripts = state.get("raw_transcripts", {})
    data_sources = state.get("data_sources", {})

    logger.info("=== NODE 4: analyze_transparency ===")
    transparency_scores: List[TransparencyScore] = []

    for quarter in quarters:
        logger.info("  Scoring transparency for %s", quarter)
        if data_sources.get(quarter, {}).get("transcript") == "missing":
            logger.warning("    → Transcript missing — setting neutral score (50)")
            transparency_scores.append(
                TransparencyScore(
                    quarter=quarter,
                    score=50.0,
                    evasion_count=0,
                    jargon_density=0.0,
                    pivot_count=0,
                    reasoning="Transcript unavailable — score set to neutral (50/100). No evasions or jargon detected because there is no Q&A content to evaluate.",
                    source_excerpts=[],
                )
            )
            continue

        qa_chunks = qdrant.similarity_search(
            "analyst question management response answer",
            ticker=ticker,
            quarter=quarter,
            doc_type="transcript",
            section="qa",
            k=8,
        )
        if not qa_chunks:
            logger.info("    No qa-section chunks — retrying without section filter")
            qa_chunks = qdrant.similarity_search(
                "question answer response",
                ticker=ticker,
                quarter=quarter,
                k=6,
            )

        logger.info("    Q&A chunks retrieved: %d", len(qa_chunks))
        if not qa_chunks:
            logger.warning("    → No Q&A content found — scoring 0")
            transparency_scores.append(
                TransparencyScore(
                    quarter=quarter,
                    score=0.0,
                    evasion_count=0,
                    jargon_density=0.0,
                    pivot_count=0,
                    reasoning="No Q&A content found in indexed documents.",
                    source_excerpts=[],
                )
            )
            continue

        qa_context = "\n\n---\n\n".join(filter(None, qa_chunks))

        user_msg = USER_PROMPT.format(
            qa_context=qa_context[:6000],
            quarter=quarter,
        )

        logger.info("    Calling GPT-4o for transparency scoring...")
        try:
            result = llm_transparency.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=user_msg),
            ])
            logger.info("    → Transparency score: %.1f/100 | Evasions: %d | Pivots: %d | Jargon: %.2f",
                        result.score, result.evasion_count, result.pivot_count, result.jargon_density)
            transparency_scores.append(result)
        except Exception as e:
            logger.error("    → GPT-4o call failed: %s", e)
            transparency_scores.append(
                TransparencyScore(
                    quarter=quarter,
                    score=50.0,
                    evasion_count=0,
                    jargon_density=0.0,
                    pivot_count=0,
                    reasoning=f"Analysis error: {str(e)}",
                    source_excerpts=qa_chunks[:2],
                )
            )

    return {
        "transparency_scores": transparency_scores,
        "status_message": "analyze_transparency",
    }


if __name__ == "__main__":
    state = {
        "ticker": "AAPL",
        "quarters": ["Q1_2024"],
        "raw_transcripts": {"Q1_2024": "Analyst: Can you give us more detail on margins? CEO: We don't disclose that breakdown."},
        "data_sources": {"Q1_2024": {"transcript": "tavily"}},
    }
    result = run(state)
    for ts in result["transparency_scores"]:
        print(ts.model_dump())
