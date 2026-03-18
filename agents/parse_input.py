"""Node 1 — parse_input: Extract and validate ticker + quarter list from UI input."""
from __future__ import annotations

import logging
import re
from datetime import datetime
from typing import Dict, List

from schemas.models import AnalysisState

logger = logging.getLogger(__name__)


def _current_quarter() -> tuple[int, int]:
    """Return (year, quarter) for the most recently completed calendar quarter.

    Capped at Q3 2025 because Q4 2025 data is not yet available for most firms.
    """
    now = datetime.now()
    year, month = now.year, now.month
    completed_q = (month - 1) // 3  # quarter that just ended
    if completed_q == 0:
        year, q = year - 1, 4
    else:
        q = completed_q
    # Hard cap — do not go beyond Q3 2025
    if year > 2025 or (year == 2025 and q > 3):
        return 2025, 3
    return year, q


def _generate_quarters(n: int) -> List[str]:
    """
    Generate n quarter labels counting backwards from the most recently
    completed quarter, in format 'Q{N}_{YEAR}'.
    """
    year, q = _current_quarter()
    quarters = []
    for _ in range(n):
        quarters.append(f"Q{q}_{year}")
        q -= 1
        if q == 0:
            q = 4
            year -= 1
    return quarters


def run(state: AnalysisState) -> Dict:
    ticker = str(state.get("ticker", "")).upper().strip()
    n_quarters = len(state.get("quarters", []))

    logger.info("=== NODE 1: parse_input ===")
    logger.info("  Ticker: %s | Quarters requested: %d", ticker, n_quarters)

    # Validate ticker format
    if not re.match(r"^[A-Z]{1,5}$", ticker):
        logger.warning("  Invalid ticker format: '%s'", ticker)
        return {
            "status_message": f"Invalid ticker '{ticker}'. Must be 1-5 uppercase letters.",
            "quarters": [],
        }

    quarters = _generate_quarters(n_quarters)
    logger.info("  Generated quarters: %s", quarters)

    return {
        "ticker": ticker,
        "quarters": quarters,
        "raw_filings": {},
        "raw_transcripts": {},
        "raw_prices": {},
        "raw_analyst_estimates": {},
        "guidance_scores": [],
        "transparency_scores": [],
        "conviction_scores": [],
        "credibility_scores": [],
        "sentiment_analyses": [],
        "stock_movements": [],
        "outlook": None,
        "critique": None,
        "data_sources": {},
        "status_message": "parse_input",
    }


if __name__ == "__main__":
    state = {"ticker": "AAPL", "quarters": ["placeholder"] * 4}
    result = run(state)
    print("Quarters:", result["quarters"])
