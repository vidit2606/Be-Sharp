"""B# BeyondNumbers — Streamlit entry point."""
from __future__ import annotations

import logging
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Configure logging — output goes to the terminal running `streamlit run main.py`
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(name)s]  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)

# Load environment variables from .env — use __file__ so this works regardless
# of which directory `streamlit run` is invoked from.
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="B# · BeyondNumbers",
    page_icon="♯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Dark theme CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Base dark theme */
    .stApp { background-color: #0e1117; color: #e2e8f0; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

    /* Cards / expanders */
    [data-testid="stExpander"] { background-color: #1a1f2e; border: 1px solid #2d3748; border-radius: 8px; }

    /* Metrics */
    [data-testid="stMetric"] { background-color: #1a1f2e; border-radius: 8px; padding: 12px; }

    /* Dataframe */
    [data-testid="stDataFrame"] { border: 1px solid #2d3748; border-radius: 8px; }

    /* Tab bar */
    [data-testid="stTabs"] button { color: #94a3b8 !important; }
    [data-testid="stTabs"] button[aria-selected="true"] { color: #4f8ef7 !important; border-bottom: 2px solid #4f8ef7; }

    /* Progress bar */
    [data-testid="stProgress"] > div > div { background-color: #4f8ef7; }

    /* Headers */
    h1, h2, h3, h4 { color: #f1f5f9 !important; }

    /* Divider */
    hr { border-color: #2d3748; }

    /* Remove padding around plotly charts */
    [data-testid="stPlotlyChart"] { padding: 0; }

    /* Score badge coloring */
    .score-green { color: #22c55e; font-weight: bold; }
    .score-yellow { color: #f59e0b; font-weight: bold; }
    .score-red { color: #ef4444; font-weight: bold; }

    /* Text inputs — dark background, light readable text */
    .stTextInput input {
        background-color: #1f2937 !important;
        color: #f1f5f9 !important;
        border: 1px solid #374151 !important;
        caret-color: #f1f5f9 !important;
    }
    .stTextInput input::placeholder { color: #6b7280 !important; }

    /* Metric component — white labels and values */
    [data-testid="stMetricLabel"] p { color: #94a3b8 !important; }
    [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
    [data-testid="stMetricValue"] div { color: #f1f5f9 !important; }
    [data-testid="stMetricDelta"] { color: #94a3b8 !important; }

    /* ---- Comprehensive dark-theme contrast fixes ---- */

    /* Body / paragraph text */
    .stApp p, .stApp li, .stApp span { color: #e2e8f0; }

    /* Markdown rendered text */
    .stMarkdown p, .stMarkdown li, .stMarkdown span { color: #e2e8f0 !important; }
    .stMarkdown strong { color: #f1f5f9 !important; }

    /* Captions */
    [data-testid="stCaptionContainer"] p { color: #94a3b8 !important; }

    /* Expander header text */
    [data-testid="stExpander"] summary p { color: #e2e8f0 !important; }
    [data-testid="stExpander"] summary span { color: #e2e8f0 !important; }

    /* Alert / info / warning / success boxes */
    [data-testid="stAlert"] p { color: #e2e8f0 !important; }
    [data-testid="stAlert"] { border-radius: 6px; }

    /* Number / slider inputs */
    .stNumberInput input {
        background-color: #1f2937 !important;
        color: #f1f5f9 !important;
        border: 1px solid #374151 !important;
    }
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] { color: #94a3b8 !important; }

    /* Select / multiselect */
    .stSelectbox label, .stMultiSelect label { color: #e2e8f0 !important; }
    .stSelectbox div[data-baseweb="select"] { background-color: #1f2937 !important; color: #f1f5f9 !important; }

    /* General labels (sliders, checkboxes, etc.) */
    .stApp label { color: #e2e8f0 !important; }

    /* Text inside expander content area */
    [data-testid="stExpander"] .stMarkdown p { color: #e2e8f0 !important; }
    [data-testid="stExpander"] [data-testid="stText"] { color: #cbd5e1 !important; }

    /* st.text() output */
    [data-testid="stText"] { color: #cbd5e1 !important; font-size: 0.85rem; }

    /* Dataframe cells */
    [data-testid="stDataFrame"] th { color: #94a3b8 !important; background-color: #111827 !important; }
    [data-testid="stDataFrame"] td { color: #e2e8f0 !important; }

    /* Sidebar collapsed toggle button — visible against dark background */
    [data-testid="collapsedControl"] {
        background-color: #1a1f2e !important;
        border: 1px solid #374151 !important;
        border-radius: 0 6px 6px 0 !important;
    }
    [data-testid="collapsedControl"] svg {
        fill: #e2e8f0 !important;
        stroke: #e2e8f0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Imports (after page config)
# ---------------------------------------------------------------------------
from ui.sidebar import drain_queue, render as render_sidebar
from ui import (
    tab_financials,
    tab_outlook,
    tab_overview,
    tab_sentiment,
    tab_stock_movement,
    tab_transparency,
)

# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main() -> None:
    # Drain the workflow queue on every rerun to process background updates
    drain_queue()

    # Sidebar (input + controls + critique panel)
    render_sidebar()

    # If workflow is still running, trigger auto-rerun for live progress
    if st.session_state.get("running"):
        import time
        time.sleep(0.5)
        st.rerun()

    # ---- Header ----
    results = st.session_state.get("results")
    running = st.session_state.get("running", False)

    if not results and not running:
        _render_landing()
        return

    if running and not results:
        _render_loading()
        return

    if results:
        _render_results(results)


def _render_landing() -> None:
    """Landing page shown before any analysis is started."""
    st.markdown(
        """
        <div style="text-align:center; padding: 60px 20px 40px;">
            <div style="font-size:4rem; font-weight:900; color:#4f8ef7; letter-spacing:-3px; line-height:1;">B<span style="font-size:3.2rem;">#</span></div>
            <div style="font-size:0.85rem; color:#64748b; letter-spacing:0.25em; text-transform:uppercase; margin-top:4px; margin-bottom:24px;">BeyondNumbers</div>
            <p style="font-size:1.1rem; color:#94a3b8; max-width:600px; margin:auto;">
                Evaluate how accurately and transparently company management communicates
                with investors across earnings quarters. Enter a ticker and number of quarters
                in the sidebar to begin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### 🎯 Guidance Accuracy")
        st.caption("Did management deliver on its promises? Tracks estimates vs actuals for EPS, revenue, and net income.")
    with col2:
        st.markdown("#### 🗣️ Communication Quality")
        st.caption("How transparent and evasive is management in Q&A? Detects pivots, jargon overuse, and non-answers.")
    with col3:
        st.markdown("#### 📈 Sentiment Gap")
        st.caption("Compares management optimism to market/media coverage sentiment to detect overconfidence or sandbagging.")


def _render_loading() -> None:
    """Loading screen while analysis is running."""
    completed = st.session_state.get("nodes_completed", 0)
    current = st.session_state.get("current_node", "")
    paused = st.session_state.get("paused", False)

    ticker = ""
    if st.session_state.get("result_queue"):
        # Try to infer ticker from initial state — it will be set after parse_input runs
        pass

    st.markdown(
        f"""
        <div style="text-align:center; padding: 40px;">
            <h2>{"⏸ Analysis Paused" if paused else "⏳ Running Analysis..."}</h2>
            <p style="color:#94a3b8;">{"Use Resume in the sidebar to continue." if paused else "This may take a few minutes depending on data availability."}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    from workflow import TOTAL_NODES, NODE_LABELS
    progress = completed / TOTAL_NODES
    st.progress(progress)

    # Node status list
    for i, (node_name, label) in enumerate(NODE_LABELS):
        if i < completed:
            st.markdown(f"✅ {label}")
        elif node_name == current:
            st.markdown(f"{'⏸' if paused else '⏳'} **{label}**")
        else:
            st.markdown(f"⬜ {label}")


def _render_results(results: dict) -> None:
    """Render the full results UI with tabs."""
    ticker = results.get("ticker", "")
    company_name = results.get("company_name", ticker)
    quarters = results.get("quarters", [])

    st.markdown(
        f"<h2 style='color:#4f8ef7;'>{company_name} ({ticker})"
        f"<span style='font-size:0.6em; color:#64748b; font-weight:400;'> · {len(quarters)} Quarter{'s' if len(quarters) != 1 else ''} · B# Analysis</span></h2>",
        unsafe_allow_html=True,
    )

    tabs = st.tabs([
        "📋 Overview",
        "💰 Financials",
        "🗣️ Transparency",
        "💬 Sentiment",
        "📈 Stock Movement",
        "🔭 Outlook",
    ])

    with tabs[0]:
        tab_overview.render(results)

    with tabs[1]:
        tab_financials.render(results)

    with tabs[2]:
        tab_transparency.render(results)

    with tabs[3]:
        tab_sentiment.render(results)

    with tabs[4]:
        tab_stock_movement.render(results)

    with tabs[5]:
        tab_outlook.render(results)


if __name__ == "__main__":
    main()
