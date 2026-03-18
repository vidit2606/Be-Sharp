"""yfinance client — analyst estimates, recommendations, price targets, and upgrade history.

Note: yfinance data reflects the *current* analyst consensus, not perfectly historical
per-quarter snapshots. It is most useful as context for recent sentiment and estimates,
particularly when Polygon/Benzinga and Tavily sources have limited coverage.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import streamlit as st

logger = logging.getLogger(__name__)

try:
    import yfinance as yf
    _HAS_YFINANCE = True
except ImportError:
    _HAS_YFINANCE = False


def _check() -> None:
    if not _HAS_YFINANCE:
        raise ImportError("yfinance not installed. Run: pip install yfinance")


def _parse_quarter(quarter_label: str):
    """Parse 'Q1_2024' → (2024, 1)."""
    parts = quarter_label.split("_")
    return int(parts[1]), int(parts[0].replace("Q", ""))


def _safe_df_to_str(df, max_rows: int = 10) -> str:
    """Convert a DataFrame to a compact string; return '' on failure."""
    try:
        if df is None or df.empty:
            return ""
        return df.head(max_rows).to_string()
    except Exception:
        return ""


@st.cache_data(ttl=3600)
def get_analyst_data_text(ticker: str, quarter_label: str) -> str:
    """
    Assemble a comprehensive analyst text block from yfinance for the given ticker/quarter.

    Sections included (when available):
      • Analyst price targets (current consensus low/mean/high)
      • Recommendation summary (buy/hold/sell distribution, recent periods)
      • EPS estimates (next quarters and full year)
      • Revenue estimates
      • Historical EPS actuals vs. estimates (to cross-check guidance accuracy)
      • Recent analyst upgrades / downgrades (last 20 actions)

    Returns a formatted plain-text string for LLM ingestion, or "" on failure.
    """
    _check()
    year, q = _parse_quarter(quarter_label)

    try:
        t = yf.Ticker(ticker.upper())
        parts: List[str] = [
            f"=== Analyst Data — {ticker.upper()} {quarter_label} (yfinance) ===",
        ]

        # ------------------------------------------------------------------ #
        # 1. Price targets
        # ------------------------------------------------------------------ #
        try:
            pt = t.analyst_price_targets
            if pt:
                lines = ["--- Price Targets ---"]
                for key in ("current", "low", "mean", "high", "numberOfAnalysts"):
                    val = pt.get(key)
                    if val is not None:
                        label = key.replace("_", " ").title()
                        # Numeric values: format as currency except numberOfAnalysts
                        if key == "numberOfAnalysts":
                            lines.append(f"  {label}: {int(val)}")
                        else:
                            lines.append(f"  {label}: ${val:.2f}")
                parts.append("\n".join(lines))
        except Exception as e:
            logger.debug("yfinance price targets failed (%s %s): %s", ticker, quarter_label, e)

        # ------------------------------------------------------------------ #
        # 2. Analyst recommendation distribution (recent periods)
        # ------------------------------------------------------------------ #
        try:
            rec = t.recommendations_summary
            text = _safe_df_to_str(rec, max_rows=5)
            if text:
                parts.append(f"--- Analyst Recommendation Distribution (periods: 0q=current, -1q=last qtr) ---\n{text}")
        except Exception as e:
            logger.debug("yfinance recommendations_summary failed (%s %s): %s", ticker, quarter_label, e)

        # ------------------------------------------------------------------ #
        # 3. EPS estimates (forward)
        # ------------------------------------------------------------------ #
        try:
            eps = t.earnings_estimate
            text = _safe_df_to_str(eps, max_rows=4)
            if text:
                parts.append(f"--- EPS Estimates (forward quarters/years) ---\n{text}")
        except Exception as e:
            logger.debug("yfinance earnings_estimate failed (%s %s): %s", ticker, quarter_label, e)

        # ------------------------------------------------------------------ #
        # 4. Revenue estimates (forward)
        # ------------------------------------------------------------------ #
        try:
            rev = t.revenue_estimate
            text = _safe_df_to_str(rev, max_rows=4)
            if text:
                parts.append(f"--- Revenue Estimates (forward quarters/years) ---\n{text}")
        except Exception as e:
            logger.debug("yfinance revenue_estimate failed (%s %s): %s", ticker, quarter_label, e)

        # ------------------------------------------------------------------ #
        # 5. Historical EPS actuals vs. estimates
        # ------------------------------------------------------------------ #
        try:
            hist = t.earnings_history
            if hist is not None and not hist.empty:
                # Filter to rows from the target year if possible
                if hasattr(hist.index, "year"):
                    hist_filtered = hist[hist.index.year == year]
                else:
                    hist_str = hist.index.astype(str)
                    hist_filtered = hist[hist_str.str.contains(str(year), na=False)]

                if hist_filtered.empty:
                    hist_filtered = hist.head(8)

                text = _safe_df_to_str(hist_filtered, max_rows=8)
                if text:
                    parts.append(
                        f"--- Historical EPS: Actual vs Estimate ({year}) ---\n{text}"
                    )
        except Exception as e:
            logger.debug("yfinance earnings_history failed (%s %s): %s", ticker, quarter_label, e)

        # ------------------------------------------------------------------ #
        # 6. Recent upgrades / downgrades
        # ------------------------------------------------------------------ #
        try:
            upd = t.upgrades_downgrades
            if upd is not None and not upd.empty:
                # Show at most 20 most recent actions
                recent = upd.head(20)
                cols = [c for c in ("Firm", "ToGrade", "FromGrade", "Action") if c in recent.columns]
                text = _safe_df_to_str(recent[cols] if cols else recent, max_rows=20)
                if text:
                    parts.append(f"--- Recent Analyst Upgrades / Downgrades ---\n{text}")
        except Exception as e:
            logger.debug("yfinance upgrades_downgrades failed (%s %s): %s", ticker, quarter_label, e)

        if len(parts) == 1:
            # Only the header — nothing actually fetched
            return ""

        return "\n\n".join(parts)

    except Exception as e:
        logger.warning("yfinance get_analyst_data_text failed for %s %s: %s", ticker, quarter_label, e)
        return ""


if __name__ == "__main__":
    text = get_analyst_data_text("AAPL", "Q1_2024")
    print(text[:2000] if text else "No data returned")
