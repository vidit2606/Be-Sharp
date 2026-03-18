"""Node 11 — format_output: Serialize all state into JSON-safe dicts for Streamlit."""
from __future__ import annotations

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

from schemas.models import AnalysisState


def _safe_dump(obj: Any) -> Any:
    """Recursively convert Pydantic models and enums to plain dicts/values."""
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return {k: _safe_dump(v) for k, v in obj.model_dump().items()}
    if isinstance(obj, list):
        return [_safe_dump(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _safe_dump(v) for k, v in obj.items()}
    if hasattr(obj, "value"):  # Enum
        return obj.value
    return obj


def run(state: AnalysisState) -> Dict:
    """
    Convert all Pydantic objects to JSON-serializable dicts.
    The result is stored and consumed by the Streamlit UI via st.session_state.
    """
    logger.info("=== NODE 11: format_output ===")
    logger.info("  Serializing results for ticker: %s | Quarters: %s",
                state.get("ticker"), state.get("quarters"))
    results = {
        "ticker": state.get("ticker", ""),
        "company_name": state.get("company_name", state.get("ticker", "")),
        "quarters": state.get("quarters", []),
        "data_sources": state.get("data_sources", {}),
        "guidance_scores": [_safe_dump(g) for g in state.get("guidance_scores", [])],
        "transparency_scores": [_safe_dump(t) for t in state.get("transparency_scores", [])],
        "conviction_scores": [_safe_dump(c) for c in state.get("conviction_scores", [])],
        "credibility_scores": [_safe_dump(c) for c in state.get("credibility_scores", [])],
        "sentiment_analyses": [_safe_dump(s) for s in state.get("sentiment_analyses", [])],
        "stock_movements": [_safe_dump(m) for m in state.get("stock_movements", [])],
        "outlook": _safe_dump(state.get("outlook")),
        "critique": _safe_dump(state.get("critique")),
        # Raw prices needed for stock chart
        "raw_prices": state.get("raw_prices", {}),
    }

    logger.info("  ✓ Serialization complete — guidance: %d | transparency: %d | conviction: %d | "
                "credibility: %d | sentiment: %d | stock_movements: %d",
                len(results["guidance_scores"]),
                len(results["transparency_scores"]),
                len(results["conviction_scores"]),
                len(results["credibility_scores"]),
                len(results["sentiment_analyses"]),
                len(results["stock_movements"]))
    logger.info("=== WORKFLOW COMPLETE ===")
    return {
        "status_message": "complete",
        # Pass results through state so workflow can surface them
        "_formatted_results": results,
    }


if __name__ == "__main__":
    import json
    state = {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "quarters": ["Q1_2024"],
        "guidance_scores": [],
        "transparency_scores": [],
        "conviction_scores": [],
        "credibility_scores": [],
        "sentiment_analyses": [],
        "stock_movements": [],
        "outlook": None,
        "critique": None,
        "data_sources": {},
        "raw_prices": {},
    }
    result = run(state)
    print(json.dumps(result["_formatted_results"], indent=2, default=str))
