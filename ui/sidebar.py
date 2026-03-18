"""Sidebar — input controls, session management, critique panel."""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Any, Dict

import streamlit as st

logger = logging.getLogger(__name__)

from workflow import NODE_LABELS, TOTAL_NODES, build_graph


# ---------------------------------------------------------------------------
# Workflow runner (background thread)
# ---------------------------------------------------------------------------

def _run_workflow(
    ticker: str,
    n_quarters: int,
    result_queue: queue.Queue,
    stop_event: threading.Event,
    pause_event: threading.Event,
) -> None:
    """Run the LangGraph workflow in a background thread, streaming events to the queue."""
    try:
        graph = build_graph()
        initial_state = {
            "ticker": ticker,
            "quarters": ["placeholder"] * n_quarters,  # parse_input will generate proper labels
            "status_message": "starting",
        }

        for event in graph.stream(initial_state, stream_mode="updates"):
            # Check stop signal
            if stop_event.is_set():
                result_queue.put({"type": "stopped"})
                return

            # Check pause signal — block until resumed or stopped
            while pause_event.is_set():
                time.sleep(0.2)
                if stop_event.is_set():
                    result_queue.put({"type": "stopped"})
                    return

            result_queue.put({"type": "update", "data": event})

        # Signal completion
        result_queue.put({"type": "done"})

    except Exception as e:
        result_queue.put({"type": "error", "message": str(e)})


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------

def _init_session_state() -> None:
    defaults = {
        "running": False,
        "paused": False,
        "results": None,
        "error": None,
        "current_node": "",
        "nodes_completed": 0,
        "worker_thread": None,
        "result_queue": None,
        "stop_event": None,
        "pause_event": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _stop_workflow() -> None:
    """Signal the worker thread to stop and reset running state."""
    if st.session_state.get("stop_event"):
        st.session_state["stop_event"].set()
    st.session_state["running"] = False
    st.session_state["paused"] = False
    st.session_state["current_node"] = ""
    st.session_state["nodes_completed"] = 0


def _start_workflow(ticker: str, n_quarters: int) -> None:
    """Start a new workflow in the background."""
    _stop_workflow()
    time.sleep(0.1)  # Let previous thread wind down

    result_queue: queue.Queue = queue.Queue()
    stop_event = threading.Event()
    pause_event = threading.Event()

    thread = threading.Thread(
        target=_run_workflow,
        args=(ticker, n_quarters, result_queue, stop_event, pause_event),
        daemon=True,
    )

    st.session_state["result_queue"] = result_queue
    st.session_state["stop_event"] = stop_event
    st.session_state["pause_event"] = pause_event
    st.session_state["worker_thread"] = thread
    st.session_state["running"] = True
    st.session_state["paused"] = False
    st.session_state["results"] = None
    st.session_state["error"] = None
    st.session_state["nodes_completed"] = 0
    st.session_state["current_node"] = "Starting..."

    thread.start()


# ---------------------------------------------------------------------------
# Queue drainer — called every Streamlit rerun to consume queue events
# ---------------------------------------------------------------------------

def drain_queue() -> None:
    """
    Non-blocking drain of the result queue.
    Called from main.py at the top of each rerun to update session state.
    """
    if not st.session_state.get("running"):
        return

    q: queue.Queue = st.session_state.get("result_queue")
    if q is None:
        return

    latest_results = None
    while True:
        try:
            event = q.get_nowait()
        except queue.Empty:
            break

        if event["type"] == "update":
            data = event["data"]
            # Extract node name from the update dict key (LangGraph stream key = node name)
            for node_name, node_output in data.items():
                logger.info("drain_queue: received update from node '%s' | keys: %s",
                            node_name, list((node_output or {}).keys()))
                st.session_state["current_node"] = node_name
                st.session_state["nodes_completed"] = min(
                    st.session_state["nodes_completed"] + 1,
                    TOTAL_NODES,
                )
                # Extract formatted results if format_output ran.
                # Save immediately (not just at "done") so results survive even
                # if "done" arrives in a separate drain_queue() call.
                if "_formatted_results" in (node_output or {}):
                    latest_results = node_output["_formatted_results"]
                    st.session_state["results"] = latest_results
                    logger.info("drain_queue: _formatted_results captured — %d quarters",
                                len(latest_results.get("quarters", [])))

        elif event["type"] == "done":
            st.session_state["running"] = False
            st.session_state["current_node"] = "complete"
            # Results may have been saved above; keep them if still set
            if latest_results:
                st.session_state["results"] = latest_results
            logger.info("drain_queue: workflow done | results in session: %s",
                        st.session_state.get("results") is not None)

        elif event["type"] == "stopped":
            st.session_state["running"] = False

        elif event["type"] == "error":
            st.session_state["running"] = False
            st.session_state["error"] = event.get("message", "Unknown error")

    if latest_results:
        st.session_state["results"] = latest_results


# ---------------------------------------------------------------------------
# Sidebar renderer
# ---------------------------------------------------------------------------

def render() -> None:
    _init_session_state()

    with st.sidebar:
        st.markdown(
            "<div style='text-align:center; padding:12px 0 4px;'>"
            "<span style='font-size:1.8rem; font-weight:900; color:#4f8ef7; letter-spacing:-2px;'>B<span style='font-size:1.5rem;'>#</span></span>"
            "<div style='font-size:0.65rem; color:#64748b; letter-spacing:0.2em; text-transform:uppercase;'>BeyondNumbers</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown("#### 🔍 Analysis Controls")
        st.divider()

        # ---- Ticker input ----
        ticker_input = st.text_input(
            "Stock Ticker",
            value="AAPL",
            max_chars=5,
            placeholder="e.g. AAPL, MSFT, NVDA",
            disabled=st.session_state["running"],
        ).upper().strip()

        # ---- Quarter slider ----
        n_quarters = st.slider(
            "Quarters to Analyze",
            min_value=1,
            max_value=12,
            value=4,
            help="Starting from the most recent completed quarter, going backwards.",
            disabled=st.session_state["running"],
        )

        # ---- Validation ----
        ticker_valid = bool(re.match(r"^[A-Z]{1,5}$", ticker_input))
        if ticker_input and not ticker_valid:
            st.error("Invalid ticker. Use 1-5 uppercase letters.")

        st.divider()

        # ---- Action buttons ----
        col_start, col_stop = st.columns(2)

        with col_start:
            if not st.session_state["running"]:
                if st.button(
                    "▶ Analyze",
                    width="stretch",
                    disabled=not ticker_valid,
                    type="primary",
                ):
                    _start_workflow(ticker_input, n_quarters)
                    st.rerun()
            else:
                pause_label = "⏸ Pause" if not st.session_state["paused"] else "▶ Resume"
                if st.button(pause_label, width="stretch"):
                    if st.session_state["paused"]:
                        st.session_state["pause_event"].clear()
                        st.session_state["paused"] = False
                    else:
                        st.session_state["pause_event"].set()
                        st.session_state["paused"] = True

        with col_stop:
            if st.button(
                "⏹ Stop",
                width="stretch",
                disabled=not st.session_state["running"] and st.session_state["results"] is None,
            ):
                _stop_workflow()
                st.rerun()

        # ---- Progress ----
        if st.session_state["running"]:
            completed = st.session_state["nodes_completed"]
            current = st.session_state["current_node"]
            progress = completed / TOTAL_NODES
            st.progress(progress)

            # Find human-readable label for current node
            node_label = current
            for node_name, label in NODE_LABELS:
                if node_name == current:
                    node_label = label
                    break

            status_text = "⏸ Paused" if st.session_state["paused"] else f"⏳ {node_label}..."
            st.caption(status_text)

        elif st.session_state["current_node"] == "complete":
            st.success("✅ Analysis complete!")

        # ---- Error display ----
        if st.session_state.get("error"):
            st.error(f"Error: {st.session_state['error']}")

        # ---- Data Availability panel ----
        results = st.session_state.get("results")
        if results and results.get("data_sources"):
            st.divider()
            with st.expander("📋 Data Availability", expanded=False):
                data_sources = results.get("data_sources", {})
                analysis_quarters = results.get("quarters", list(data_sources.keys()))
                for quarter, sources in data_sources.items():
                    if quarter not in analysis_quarters:
                        continue  # skip anchor quarter — internal reference only
                    missing = [k for k, v in sources.items() if v == "missing"]
                    if missing:
                        st.warning(f"{quarter}: Missing — {', '.join(missing)}")
                    else:
                        st.success(f"{quarter}: All data retrieved")
