"""Reusable Plotly chart builders for the Streamlit UI."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Color palette (dark theme)
# ---------------------------------------------------------------------------
DARK_BG = "#0e1117"
CARD_BG = "#1a1f2e"
ACCENT_BLUE = "#4f8ef7"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_YELLOW = "#f59e0b"
ACCENT_PURPLE = "#a855f7"
TEXT_COLOR = "#e2e8f0"
GRID_COLOR = "#2d3748"

PLOTLY_DARK_LAYOUT = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor=CARD_BG,
    font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
    xaxis=dict(gridcolor=GRID_COLOR, linecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, linecolor=GRID_COLOR),
    margin=dict(l=40, r=40, t=50, b=40),
)


def _quarter_sort_key(q: str) -> tuple:
    """Parse 'Q1_2024' → (2024, 1) for chronological sort. Unknown quarters sort last."""
    try:
        parts = q.split("_")
        q_num = int(parts[0].replace("Q", ""))
        year = int(parts[1])
        return (year, q_num)
    except (ValueError, IndexError, AttributeError):
        return (9999, 9)


def score_color(score: Optional[float]) -> str:
    if score is None:
        return "#6b7280"
    if score >= 70:
        return ACCENT_GREEN
    if score >= 40:
        return ACCENT_YELLOW
    return ACCENT_RED


# ---------------------------------------------------------------------------
# Gauge chart
# ---------------------------------------------------------------------------

def gauge_chart(
    value: float,
    title: str = "Score",
    max_val: float = 100,
    height: int = 280,
) -> go.Figure:
    color = score_color(value)
    fig = go.Figure(go.Indicator(
        mode="gauge",          # gauge only — score shown as annotation below arch
        value=value,
        title={"text": title, "font": {"size": 15, "color": TEXT_COLOR}},
        domain={"x": [0, 1], "y": [0.18, 1]},   # leave bottom 18% for score label
        gauge={
            "axis": {
                "range": [0, max_val],
                "tickcolor": TEXT_COLOR,
                "tickfont": {"color": TEXT_COLOR, "size": 10},
                "tickvals": [0, 25, 50, 75, 100],
            },
            "bar": {"color": color, "thickness": 0.35},
            "bgcolor": CARD_BG,
            "bordercolor": GRID_COLOR,
            "steps": [
                {"range": [0, 40], "color": "#3b0f0f"},
                {"range": [40, 70], "color": "#3b2f0f"},
                {"range": [70, 100], "color": "#0f3b1f"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": value,
            },
        },
    ))
    # Score number shown below the arch so it doesn't overlap
    fig.add_annotation(
        x=0.5, y=0.08,
        xref="paper", yref="paper",
        text=f"<b>{value:.0f} / {int(max_val)}</b>",
        font=dict(size=32, color=TEXT_COLOR, family="Inter, sans-serif"),
        showarrow=False,
        align="center",
    )
    fig.update_layout(
        height=height,
        paper_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR),
        margin=dict(l=30, r=30, t=20, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Stacked bar — sub-scores breakdown
# ---------------------------------------------------------------------------

def sub_scores_bar(
    guidance: Optional[float],
    transparency: Optional[float],
    conviction: Optional[float],
) -> go.Figure:
    """Vertical bar chart showing the three sub-scores side by side."""
    categories = ["Guidance", "Transparency", "Conviction"]
    raw_values = [guidance, transparency, conviction]
    values = [v or 0 for v in raw_values]
    colors = [score_color(v) for v in raw_values]
    labels = [f"{v:.0f}" if v is not None else "N/A" for v in raw_values]

    fig = go.Figure(go.Bar(
        x=categories,
        y=values,
        marker=dict(
            color=colors,
            line=dict(color="#6b7280", width=1.5),   # border around each bar
        ),
        text=labels,
        textposition="outside",
        textfont=dict(color=TEXT_COLOR, size=14, family="Inter, sans-serif"),
        width=0.5,
    ))
    fig.update_layout(
        height=220,
        showlegend=False,
        yaxis=dict(
            range=[0, 120],
            showticklabels=True,
            showgrid=True,
            zeroline=True,
            zerolinecolor=GRID_COLOR,
            gridcolor=GRID_COLOR,
            tickvals=[0, 25, 50, 75, 100],
            ticktext=["0", "25", "50", "75", "100"],
            tickfont=dict(color=TEXT_COLOR, size=10),
        ),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(color=TEXT_COLOR, size=12, family="Inter, sans-serif"),
        ),
        **{k: v for k, v in PLOTLY_DARK_LAYOUT.items() if k not in ("xaxis", "yaxis", "margin")},
        margin=dict(l=45, r=10, t=30, b=10),
    )
    return fig


# ---------------------------------------------------------------------------
# Sentiment grouped bar chart
# ---------------------------------------------------------------------------

def sentiment_bar_chart(sentiment_analyses: List[Dict], per_quarter: bool = False) -> go.Figure:
    """Line chart showing management vs market/media sentiment trends across quarters."""
    # Sort chronologically so x-axis reads left → right in time
    sorted_analyses = sorted(sentiment_analyses, key=lambda s: _quarter_sort_key(s.get("quarter", "")))
    quarters = [s["quarter"] for s in sorted_analyses]
    mgmt = [s.get("management_sentiment") or 0 for s in sorted_analyses]
    market = [s.get("market_sentiment") or 0 for s in sorted_analyses]

    fig = go.Figure()

    # Management sentiment line
    fig.add_trace(go.Scatter(
        name="Management Sentiment",
        x=quarters,
        y=mgmt,
        mode="lines+markers",
        marker=dict(color=ACCENT_BLUE, size=10, symbol="circle"),
        line=dict(color=ACCENT_BLUE, width=2.5),
    ))

    # Market/media sentiment line
    fig.add_trace(go.Scatter(
        name="Market/Media Sentiment",
        x=quarters,
        y=market,
        mode="lines+markers",
        marker=dict(color=ACCENT_PURPLE, size=10, symbol="square"),
        line=dict(color=ACCENT_PURPLE, width=2.5),
    ))

    # Zero reference line
    fig.add_hline(y=0, line_dash="dash", line_color=GRID_COLOR, opacity=0.6)

    fig.update_layout(
        height=350,
        yaxis=dict(
            title="Sentiment Score",
            range=[-1.15, 1.15],
            zeroline=False,
            gridcolor=GRID_COLOR,
            tickvals=[-1, -0.5, 0, 0.5, 1],
            tickfont=dict(color=TEXT_COLOR),
        ),
        legend=dict(orientation="h", y=1.12, font=dict(color=TEXT_COLOR)),
        **{k: v for k, v in PLOTLY_DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
    )
    return fig


# ---------------------------------------------------------------------------
# Dual-axis line chart: stock price + credibility
# ---------------------------------------------------------------------------

def stock_credibility_chart(
    raw_prices: Dict[str, List[Dict]],
    credibility_scores: List[Dict],
    quarters: List[str],
    stock_movements: Optional[List[Dict]] = None,
) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Combine all OHLCV bars into one sorted list
    all_bars = []
    for q in sorted(quarters, key=_quarter_sort_key):
        for bar in raw_prices.get(q, []):
            ts = bar.get("t", 0)
            close = bar.get("c")
            if ts and close:
                all_bars.append((ts, close))
    all_bars.sort(key=lambda x: x[0])

    if all_bars:
        dates = [datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d") for ts, _ in all_bars]
        closes = [c for _, c in all_bars]
        fig.add_trace(
            go.Scatter(
                x=dates, y=closes,
                name="Stock Price",
                line=dict(color=ACCENT_BLUE, width=2),
                mode="lines",
            ),
            secondary_y=False,
        )

    # Credibility as isolated markers at earnings dates (no connecting line)
    if credibility_scores:
        # Build earnings date and swing lookup from stock_movements
        earnings_dates: Dict[str, str] = {}
        swing_map: Dict[str, Optional[float]] = {}
        for sm in (stock_movements or []):
            q = sm.get("quarter", "")
            ed = sm.get("earnings_date", "")
            if q and ed and ed != "Unknown":
                earnings_dates[q] = ed
            swing_map[q] = sm.get("swing_pct")

        cred_dates, cred_vals, hover_texts = [], [], []
        for cs in sorted(credibility_scores, key=lambda x: _quarter_sort_key(x["quarter"])):
            q = cs["quarter"]
            if q in earnings_dates:
                cred_dates.append(earnings_dates[q])
            else:
                # Fall back to quarter-end date
                try:
                    parts = q.split("_")
                    q_num = int(parts[0].replace("Q", ""))
                    year = int(parts[1])
                    q_ends = {1: f"{year}-03-31", 2: f"{year}-06-30",
                              3: f"{year}-09-30", 4: f"{year}-12-31"}
                    cred_dates.append(q_ends.get(q_num, f"{year}-12-31"))
                except (ValueError, IndexError):
                    cred_dates.append("")

            score = cs.get("weighted_score", 0)
            cred_vals.append(score)
            swing = swing_map.get(q)
            swing_str = f"<br>3-day swing: {swing:+.1f}%" if swing is not None else ""
            hover_texts.append(
                f"<b>{q}</b><br>Credibility: {score:.0f}/100{swing_str}"
            )

        fig.add_trace(
            go.Scatter(
                x=cred_dates, y=cred_vals,
                name="Credibility Score",
                mode="markers",                      # markers only — no connecting line
                marker=dict(
                    size=14, color=ACCENT_GREEN, symbol="diamond",
                    line=dict(color="#ffffff", width=1.5),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            ),
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Stock Price ($)", secondary_y=False, gridcolor=GRID_COLOR)
    fig.update_yaxes(title_text="Credibility Score (0-100)", secondary_y=True, range=[0, 100], gridcolor=GRID_COLOR)
    fig.update_layout(
        height=400,
        legend=dict(orientation="h", y=1.1),
        **PLOTLY_DARK_LAYOUT,
    )
    return fig


# ---------------------------------------------------------------------------
# Candlestick chart with earnings annotations
# ---------------------------------------------------------------------------

def earnings_candlestick(
    raw_prices: Dict[str, List[Dict]],
    stock_movements: List[Dict],
    credibility_scores: List[Dict],
    quarters: List[str],
) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    # Aggregate OHLCV
    all_bars: Dict[str, Dict] = {}
    for q in quarters:
        for bar in raw_prices.get(q, []):
            ts = bar.get("t", 0)
            date_str = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")
            all_bars[date_str] = bar

    if all_bars:
        sorted_bars = sorted(all_bars.items())
        dates = [d for d, _ in sorted_bars]
        opens = [b.get("o") for _, b in sorted_bars]
        highs = [b.get("h") for _, b in sorted_bars]
        lows = [b.get("l") for _, b in sorted_bars]
        closes = [b.get("c") for _, b in sorted_bars]

        fig.add_trace(
            go.Candlestick(
                x=dates, open=opens, high=highs, low=lows, close=closes,
                name="Price",
                increasing_line_color=ACCENT_GREEN,
                decreasing_line_color=ACCENT_RED,
            ),
            secondary_y=False,
        )

    # Earnings date: shade T-1 to T+1 window + dotted vertical line at T0
    for sm in stock_movements:
        ed = sm.get("earnings_date")
        swing = sm.get("swing_pct")
        quarter = sm.get("quarter", "")
        if not ed or ed == "Unknown":
            continue
        color = ACCENT_GREEN if (swing or 0) > 0 else ACCENT_RED

        # Shade the T-1 → T+1 announcement window
        try:
            from datetime import timedelta as _td
            ed_dt = datetime.strptime(ed, "%Y-%m-%d")
            t_minus_1 = (ed_dt - _td(days=1)).strftime("%Y-%m-%d")
            t_plus_1  = (ed_dt + _td(days=1)).strftime("%Y-%m-%d")
            fig.add_vrect(
                x0=t_minus_1, x1=t_plus_1,
                fillcolor=color, opacity=0.10,
                layer="below", line_width=0,
            )
        except (ValueError, TypeError):
            pass

        # Dotted vertical line at earnings date (T0)
        fig.add_vline(x=ed, line_dash="dot", line_color=color, opacity=0.9, line_width=2)
        if swing is not None:
            fig.add_annotation(
                x=ed,
                y=1.05,
                yref="paper",
                text=f"{quarter}<br>{swing:+.1f}%",
                showarrow=False,
                font=dict(size=10, color=color),
                bgcolor=CARD_BG,
                bordercolor=color,
            )

    # Credibility markers at earnings dates (no connecting line)
    if credibility_scores:
        # Build earnings date and swing lookup from stock_movements
        earn_dates: Dict[str, str] = {}
        swing_map: Dict[str, Optional[float]] = {}
        for sm in stock_movements:
            q = sm.get("quarter", "")
            ed = sm.get("earnings_date", "")
            if q and ed and ed != "Unknown":
                earn_dates[q] = ed
            swing_map[q] = sm.get("swing_pct")

        cred_dates, cred_vals, hover_texts = [], [], []
        for cs in sorted(credibility_scores, key=lambda x: _quarter_sort_key(x["quarter"])):
            q = cs["quarter"]
            if q in earn_dates:
                cred_dates.append(earn_dates[q])
            else:
                try:
                    parts = q.split("_")
                    q_num = int(parts[0].replace("Q", ""))
                    year = int(parts[1])
                    q_ends = {1: f"{year}-03-31", 2: f"{year}-06-30",
                              3: f"{year}-09-30", 4: f"{year}-12-31"}
                    cred_dates.append(q_ends.get(q_num, f"{year}-12-31"))
                except (ValueError, IndexError):
                    cred_dates.append("")

            score = cs.get("weighted_score", 0)
            cred_vals.append(score)
            swing = swing_map.get(q)
            swing_str = f"<br>3-day swing: {swing:+.1f}%" if swing is not None else ""
            hover_texts.append(
                f"<b>{q}</b><br>Credibility: {score:.0f}/100{swing_str}"
            )

        fig.add_trace(
            go.Scatter(
                x=cred_dates, y=cred_vals,
                name="Credibility",
                mode="markers",                     # markers only — no connecting line
                marker=dict(
                    color=ACCENT_BLUE, size=12, symbol="diamond",
                    line=dict(color="#ffffff", width=1.5),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hover_texts,
            ),
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Price ($)", secondary_y=False)
    fig.update_yaxes(title_text="Credibility (0-100)", secondary_y=True, range=[0, 100])
    fig.update_layout(
        xaxis_rangeslider_visible=False,
        height=500,
        **PLOTLY_DARK_LAYOUT,
    )
    return fig


# ---------------------------------------------------------------------------
# Risk/opportunity scatter matrix
# ---------------------------------------------------------------------------

def risk_opportunity_scatter(risks: List[Dict], opportunities: List[Dict]) -> go.Figure:
    """Scatter plot using LLM-scored likelihood (x) and impact (y) per RiskItem."""

    def _desc(item) -> str:
        d = item.get("description", str(item)) if isinstance(item, dict) else str(item)
        return (d[:35] + "…") if len(d) > 35 else d

    def _x(item) -> float:
        return float(item.get("likelihood", 0.5)) if isinstance(item, dict) else 0.5

    def _y(item) -> float:
        return float(item.get("impact", 0.5)) if isinstance(item, dict) else 0.5

    fig = go.Figure()

    if risks:
        fig.add_trace(go.Scatter(
            x=[_x(r) for r in risks],
            y=[_y(r) for r in risks],
            mode="markers+text",
            marker=dict(color=ACCENT_RED, size=14, opacity=0.8, symbol="circle"),
            text=[_desc(r) for r in risks],
            textposition="top center",
            textfont=dict(size=10, color=TEXT_COLOR),
            name="Risks",
            hovertemplate="<b>%{text}</b><br>Likelihood: %{x:.0%}<br>Impact: %{y:.0%}<extra></extra>",
        ))

    if opportunities:
        fig.add_trace(go.Scatter(
            x=[_x(o) for o in opportunities],
            y=[_y(o) for o in opportunities],
            mode="markers+text",
            marker=dict(color=ACCENT_GREEN, size=14, opacity=0.8, symbol="star"),
            text=[_desc(o) for o in opportunities],
            textposition="top center",
            textfont=dict(size=10, color=TEXT_COLOR),
            name="Opportunities",
            hovertemplate="<b>%{text}</b><br>Likelihood: %{x:.0%}<br>Impact: %{y:.0%}<extra></extra>",
        ))

    # Quadrant dividers at 0.5 / 0.5
    fig.add_hline(y=0.5, line_dash="dot", line_color=GRID_COLOR, opacity=0.5)
    fig.add_vline(x=0.5, line_dash="dot", line_color=GRID_COLOR, opacity=0.5)

    # Quadrant labels
    for x, y, label in [
        (0.18, 0.92, "High Impact / Low Likelihood"),
        (0.78, 0.92, "High Impact / High Likelihood"),
        (0.18, 0.08, "Low Impact / Low Likelihood"),
        (0.78, 0.08, "Low Impact / High Likelihood"),
    ]:
        fig.add_annotation(
            x=x, y=y, xref="paper", yref="paper",
            text=label, showarrow=False,
            font=dict(size=9, color="#6b7280"),
        )

    fig.update_layout(
        xaxis=dict(title="Likelihood →", range=[0, 1.05], gridcolor=GRID_COLOR,
                   tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1.0]),
        yaxis=dict(title="Impact ↑", range=[0, 1.1], gridcolor=GRID_COLOR,
                   tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1.0]),
        height=420,
        **{k: v for k, v in PLOTLY_DARK_LAYOUT.items() if k not in ("xaxis", "yaxis")},
    )
    return fig


# ---------------------------------------------------------------------------
# Credibility trend line chart (per-quarter)
# ---------------------------------------------------------------------------

def credibility_trend_chart(
    credibility_scores: List[Dict],
    stock_movements: Optional[List[Dict]] = None,
) -> go.Figure:
    """Line + markers chart of weighted_score per quarter, chronological order.

    Marker colors follow thresholds: ≥75 green · 50–74 yellow · <50 red.
    Horizontal reference lines at 75 (green dashed) and 50 (yellow dashed).
    X-axis labels use fiscal quarter format when stock_movements are available.
    """
    from ui.quarter_utils import fmt_quarter

    sorted_scores = sorted(credibility_scores, key=lambda x: _quarter_sort_key(x["quarter"]))

    labels = [fmt_quarter(cs["quarter"], stock_movements) for cs in sorted_scores]
    values = [cs.get("weighted_score", 0) for cs in sorted_scores]

    marker_colors = []
    for v in values:
        if v >= 75:
            marker_colors.append(ACCENT_GREEN)
        elif v >= 50:
            marker_colors.append(ACCENT_YELLOW)
        else:
            marker_colors.append(ACCENT_RED)

    hover_texts = [
        f"<b>{cs['quarter']}</b><br>Credibility: {cs.get('weighted_score', 0):.0f}/100"
        for cs in sorted_scores
    ]

    fig = go.Figure()

    # Connecting line
    fig.add_trace(go.Scatter(
        x=labels,
        y=values,
        mode="lines+markers",
        line=dict(color=ACCENT_BLUE, width=2.5),
        marker=dict(
            color=marker_colors,
            size=14,
            symbol="circle",
            line=dict(color="#ffffff", width=1.5),
        ),
        hovertemplate="%{customdata}<extra></extra>",
        customdata=hover_texts,
        showlegend=False,
    ))

    # Score labels above each marker
    fig.add_trace(go.Scatter(
        x=labels,
        y=values,
        mode="text",
        text=[f"<b>{v:.0f}</b>" for v in values],
        textposition="top center",
        textfont=dict(color=TEXT_COLOR, size=13),
        showlegend=False,
        hoverinfo="skip",
    ))

    # Reference lines at 75 and 50
    fig.add_hline(
        y=75, line_dash="dash", line_color=ACCENT_GREEN, opacity=0.4, line_width=1.5,
        annotation_text="75", annotation_position="left",
        annotation_font=dict(color=ACCENT_GREEN, size=10),
    )
    fig.add_hline(
        y=50, line_dash="dash", line_color=ACCENT_YELLOW, opacity=0.4, line_width=1.5,
        annotation_text="50", annotation_position="left",
        annotation_font=dict(color=ACCENT_YELLOW, size=10),
    )

    fig.update_layout(
        height=200,
        yaxis=dict(
            range=[0, 115],
            showgrid=True,
            gridcolor=GRID_COLOR,
            tickvals=[0, 25, 50, 75, 100],
            tickfont=dict(color=TEXT_COLOR, size=10),
            zeroline=False,
        ),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(color=TEXT_COLOR, size=10),
        ),
        **{k: v for k, v in PLOTLY_DARK_LAYOUT.items() if k not in ("xaxis", "yaxis", "margin")},
        margin=dict(l=40, r=20, t=20, b=10),
    )
    return fig
