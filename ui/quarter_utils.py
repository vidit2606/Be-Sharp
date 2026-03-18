"""Utility: format quarter labels with fiscal date range annotations.

Quarter labels in the system follow the format "Q{n}_{YYYY}" where the year
is the company's fiscal year (not calendar year). We derive an approximate
calendar date range from the earnings date stored in stock_movements.

If no earnings date is available we fall back to a readable label like "Q1 FY2025".
"""
from __future__ import annotations

from typing import Dict, List, Optional


# Calendar month-range labels, 0-indexed by quarter start month (1-based)
_MONTH_NAMES = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

# Standard calendar quarter → month range
_CALENDAR_QUARTER_MONTHS = {
    1: ("Jan", "Mar"),
    2: ("Apr", "Jun"),
    3: ("Jul", "Sep"),
    4: ("Oct", "Dec"),
}


def _infer_period_months(earnings_date: Optional[str]) -> Optional[tuple[str, str, int]]:
    """Return (start_month_name, end_month_name, year) for the fiscal period ending before earnings_date."""
    if not earnings_date:
        return None
    try:
        from datetime import datetime, timedelta
        ed = datetime.strptime(earnings_date[:10], "%Y-%m-%d")
        # Fiscal period typically ended ~30-45 days before earnings date
        period_end = ed - timedelta(days=35)
        month = period_end.month
        year = period_end.year
        # Quarter based on period-end month
        if month in (1, 2, 3):
            return (_MONTH_NAMES[1], _MONTH_NAMES[3], year)
        elif month in (4, 5, 6):
            return (_MONTH_NAMES[4], _MONTH_NAMES[6], year)
        elif month in (7, 8, 9):
            return (_MONTH_NAMES[7], _MONTH_NAMES[9], year)
        else:
            return (_MONTH_NAMES[10], _MONTH_NAMES[12], year)
    except Exception:
        return None


def fmt_quarter(quarter: str, stock_movements: Optional[List[Dict]] = None) -> str:
    """Return a display label for a quarter with date range annotation.

    Examples:
        "Q1_2025"  →  "Q1 FY2025 · Oct–Dec 2024"   (if earnings date available)
        "Q1_2025"  →  "Q1 FY2025"                   (fallback)
    """
    # Parse label
    try:
        parts = quarter.split("_")
        q_num = int(parts[0].replace("Q", ""))
        fy = int(parts[1])
    except Exception:
        return quarter

    base = f"Q{q_num} FY{fy}"

    # Try to get date range from stock_movements
    if stock_movements:
        movement_map = {m["quarter"]: m for m in stock_movements}
        sm = movement_map.get(quarter)
        earnings_date = sm.get("earnings_date") if sm else None
        period = _infer_period_months(earnings_date)
        if period:
            start_mon, end_mon, cal_year = period
            return f"{base} · {start_mon}–{end_mon} {cal_year}"

    return base
