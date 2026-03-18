"""SEC EDGAR API client — fallback for 10-K/10-Q when Polygon is unavailable."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import requests
import streamlit as st
from bs4 import BeautifulSoup
from tenacity import retry, stop_after_attempt, wait_exponential

EDGAR_BASE = "https://data.sec.gov"
EDGAR_SEARCH = "https://efts.sec.gov/LATEST/search-index"
HEADERS = {"User-Agent": "ManagementCredibilityApp research@example.com"}


@retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(3))
def _get(url: str, params: Optional[Dict] = None) -> Dict:
    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return resp.json()


@retry(wait=wait_exponential(min=2, max=10), stop=stop_after_attempt(3))
def _get_text(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    return resp.text


@st.cache_data(ttl=86400)
def get_cik(ticker: str) -> Optional[str]:
    """Resolve ticker to CIK using EDGAR company tickers JSON."""
    try:
        data = _get("https://www.sec.gov/files/company_tickers.json")
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600)
def get_recent_filings(ticker: str, form_type: str = "10-Q", limit: int = 8) -> List[Dict]:
    """Return a list of recent filings for a ticker from EDGAR submissions API."""
    cik = get_cik(ticker)
    if not cik:
        return []
    try:
        data = _get(f"{EDGAR_BASE}/submissions/CIK{cik}.json")
        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])

        results = []
        for form, date, acc, doc in zip(forms, dates, accessions, primary_docs):
            if form == form_type and len(results) < limit:
                results.append({
                    "form": form,
                    "date": date,
                    "accession": acc.replace("-", ""),
                    "primary_doc": doc,
                    "cik": cik,
                })
        return results
    except Exception:
        return []


@st.cache_data(ttl=3600)
def get_filing_text(cik: str, accession: str, primary_doc: str) -> str:
    """Download and return plain text of an EDGAR filing document."""
    acc_formatted = accession.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_formatted}/{primary_doc}"
    try:
        raw = _get_text(url)
        # Strip HTML tags if present
        if "<html" in raw.lower() or "<HTML" in raw:
            soup = BeautifulSoup(raw, "html.parser")
            text = soup.get_text(separator="\n")
        else:
            text = raw
        # Basic cleanup
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        return text[:200_000]  # cap at ~200k chars to stay within context limits
    except Exception:
        return ""


@st.cache_data(ttl=3600)
def get_filing_for_quarter(ticker: str, quarter_label: str, form_type: str = "10-Q") -> Tuple[str, str]:
    """
    Return (filing_text, source_label) for the filing closest to a quarter.
    source_label is e.g. "EDGAR 10-Q Q1_2024".
    """
    from tools.polygon_client import _parse_quarter_label, _quarter_date_range

    year, q = _parse_quarter_label(quarter_label)
    _, q_end = _quarter_date_range(year, q)

    # Q4 → use 10-K, otherwise 10-Q
    actual_form = "10-K" if q == 4 else form_type

    filings = get_recent_filings(ticker, form_type=actual_form, limit=16)
    # Find filing whose date is closest to (but after) the quarter end
    best = None
    for f in filings:
        if f["date"] >= q_end:
            if best is None or f["date"] < best["date"]:
                best = f

    if not best:
        return "", ""

    text = get_filing_text(best["cik"], best["accession"], best["primary_doc"])
    label = f"EDGAR {actual_form} {quarter_label} (filed {best['date']})"
    return text, label


if __name__ == "__main__":
    cik = get_cik("AAPL")
    print("CIK:", cik)
    filings = get_recent_filings("AAPL", "10-Q", limit=3)
    for f in filings:
        print(f["form"], f["date"], f["accession"])
