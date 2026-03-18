# Architecture — B# BeyondNumbers

## Overview

This application is a multi-agent AI pipeline built with **LangGraph** and **Streamlit**. It retrieves financial documents, earnings call transcripts, and market data for a given stock ticker, then runs a series of specialized AI agents to produce a structured management credibility assessment across multiple earnings quarters.

---

## Directory Structure

```
Final Project V3.1/
│
├── main.py                    # Streamlit app entry point
├── workflow.py                # LangGraph StateGraph definition
├── requirements.txt
├── .env.template              # API key reference
│
├── schemas/
│   └── models.py              # All Pydantic output schemas + AnalysisState TypedDict
│
├── tools/                     # External API clients (data retrieval layer)
│   ├── polygon_client.py      # Polygon.io — OHLCV, financials, news, company info
│   ├── edgar_client.py        # SEC EDGAR — 10-K and 10-Q filing retrieval
│   ├── tavily_client.py       # Tavily — transcript search, analyst opinions, news
│   └── qdrant_client.py       # Qdrant — vector indexing and similarity search
│
├── agents/                    # One file per LangGraph workflow node
│   ├── parse_input.py         # Node 1
│   ├── retrieve_data.py       # Node 2
│   ├── analyze_guidance.py    # Node 3
│   ├── analyze_transparency.py# Node 4
│   ├── analyze_conviction.py  # Node 5
│   ├── compute_credibility.py # Node 6  ─┐ parallel
│   ├── analyze_sentiment.py   # Node 7  ─┘
│   ├── analyze_stock_movement.py # Node 8
│   ├── generate_outlook.py    # Node 9
│   ├── critique_analysis.py   # Node 10
│   └── format_output.py       # Node 11
│
└── ui/                        # Streamlit UI components
    ├── sidebar.py             # Session control, threading, queue drain, critique panel
    ├── charts.py              # Reusable Plotly chart builders
    ├── quarter_utils.py       # fmt_quarter() — fiscal period annotation from earnings dates
    ├── tab_overview.py        # Overview tab
    ├── tab_financials.py      # Financials tab
    ├── tab_transparency.py    # Transparency tab
    ├── tab_sentiment.py       # Sentiment Analysis tab
    ├── tab_stock_movement.py  # Stock Movement tab
    └── tab_outlook.py         # Outlook tab
```

---

## LangGraph Workflow

The entire analysis is orchestrated as a **LangGraph `StateGraph`**, where each node is a Python function that reads from and writes to a shared `AnalysisState` TypedDict. The graph is compiled once at startup and streamed at analysis time.

### Graph Topology

```
START
  │
  ▼
parse_input          Node 1  — Validate ticker, generate quarter labels
  │
  ▼
retrieve_data        Node 2  — Fetch all raw data, index into Qdrant
  │
  ▼
analyze_guidance     Node 3  — Compare prior-quarter guidance to current actuals
  │
  ▼
analyze_transparency Node 4  — Score Q&A evasiveness and jargon density
  │
  ▼
analyze_conviction   Node 5  — Score hedging vs confident language
  │
  ├──────────────────────────┐
  ▼                          ▼
compute_credibility  Node 6  analyze_sentiment  Node 7   ← PARALLEL
  │                          │
  └──────────┬───────────────┘
             ▼
analyze_stock_movement  Node 8  — 3-day price swing around earnings dates
             │
             ▼
generate_outlook        Node 9  — Bull/bear case using live research
             │
             ▼
critique_analysis       Node 10 — Audit scores for consistency and data gaps
             │
             ▼
format_output           Node 11 — Serialize results for Streamlit
             │
            END
```

**Nodes 6 and 7 run in parallel.** After `analyze_conviction` completes, LangGraph fans out to both `compute_credibility` and `analyze_sentiment` simultaneously. Node 8 (`analyze_stock_movement`) acts as the fan-in point, waiting for both to finish before proceeding.

---

## Agent Descriptions

### Node 1 — `parse_input`
**File:** `agents/parse_input.py`

Validates the stock ticker (1–5 uppercase letters) and generates an ordered list of quarter labels in `Q{N}_{YEAR}` format (e.g., `["Q1_2025", "Q4_2024", "Q3_2024", ...]`) counting backwards from the most recently completed calendar quarter.

**Writes to state:** `ticker`, `quarters`, initial empty collections for all output fields.

---

### Node 2 — `retrieve_data`
**File:** `agents/retrieve_data.py`

The most data-intensive node. For each quarter it:

1. Fetches 10-K/10-Q filings via **Polygon** → **SEC EDGAR** fallback
2. Fetches earnings call transcripts via **Tavily** → **FMP API** → **Seeking Alpha** fallback chain
3. Fetches stock OHLCV from **Polygon** aggregates (no fallback for price data)
4. Fetches analyst estimates from **Polygon** → **Tavily** fallback
5. Splits transcripts into `prepared_remarks` and `qa` sections
6. Chunks all text (512-token chunks, 64-token overlap) and **upserts into Qdrant** with deduplication by `(ticker, quarter, doc_type, section, chunk_index)`
7. Tracks data availability in `data_sources[quarter][doc_type]` as `"retrieved"`, `"estimated"`, or `"missing"`

**Writes to state:** `raw_filings`, `raw_transcripts`, `raw_prices`, `raw_analyst_estimates`, `data_sources`

---

### Node 3 — `analyze_guidance`
**File:** `agents/analyze_guidance.py`
**LLM:** GPT-4o via `with_structured_output(GuidanceScore)`

For each quarter N, it retrieves:
- Prepared remarks from quarter N−1 (prior quarter's forward-looking statements) via Qdrant similarity search
- Financial results from quarter N (actuals) via Qdrant similarity search
- Analyst estimates from `raw_analyst_estimates`

The LLM identifies each metric for which management gave guidance, compares it to actuals, and scores each as `exceeded / met / missed`. Weighted scoring applies:
- **Weight 2.0:** EPS, net income, revenue
- **Weight 1.0:** all other metrics

Final score = `sum(metric_score × weight) / sum(weights) × 100`

**Writes to state:** `guidance_scores: List[GuidanceScore]`

---

### Node 4 — `analyze_transparency`
**File:** `agents/analyze_transparency.py`
**LLM:** GPT-4o via `with_structured_output(TransparencyScore)`

Retrieves Q&A sections from Qdrant and instructs the LLM to score transparency using a rubric:

| Signal | Effect |
|--------|--------|
| Non-answer / topic pivot | −5 per instance |
| Legal boilerplate phrase | −3 per instance |
| Jargon density > 30% | Up to −20 |
| Direct numeric response | +5 per instance |
| Unprompted negative disclosure | +10 per instance |

Baseline: 75. Clamped to 0–100. Also counts `evasion_count`, `pivot_count`, and `jargon_density`.

**Writes to state:** `transparency_scores: List[TransparencyScore]`

---

### Node 5 — `analyze_conviction`
**File:** `agents/analyze_conviction.py`
**LLM:** GPT-4o via `with_structured_output(ConvictionScore)`

Retrieves both prepared remarks and Q&A from Qdrant. Detects hedging language (e.g., "we hope", "potentially", "may") and confident language (e.g., "we will", "we are on track", "we are reiterating"). Also penalizes guidance ranges wider than 10% of the midpoint.

Baseline: 60. −3 per hedging phrase, +4 per confident phrase, −10 for wide ranges, +15 for raised guidance.

**Writes to state:** `conviction_scores: List[ConvictionScore]`

---

### Node 6 — `compute_credibility` *(parallel)*
**File:** `agents/compute_credibility.py`
**LLM:** None — pure computation

Calculates a weighted composite credibility score per quarter from the three component scores:

```
weighted_score = (guidance × 0.50) + (transparency × 0.25) + (conviction × 0.25)
```

**B# BeyondNumbers credibility formula: Guidance 50% · Transparency 25% · Conviction 25%**

Weights are defined as module-level constants and can be tuned without touching prompts. If a component score is `None` (transcript unavailable), its weight is redistributed proportionally among available scores.

**Writes to state:** `credibility_scores: List[CredibilityScore]`

---

### Node 7 — `analyze_sentiment` *(parallel)*
**File:** `agents/analyze_sentiment.py`
**LLM:** GPT-4o-mini via `with_structured_output`

Runs simultaneously with Node 6. Uses two text sources:
- Management prepared remarks → `management_sentiment` score (−1 to +1) via Qdrant similarity search
- Post-earnings media coverage → `market_sentiment` score (−1 to +1) via **Tavily live search**
  (WSJ, FT, CNBC, Reuters, MarketWatch — 3-day window after earnings date, `include_domains` filtered)

Uses LLM-only scoring (no VADER) because financial jargon degrades lexicon-based accuracy.

```
gap = management_sentiment − market_sentiment   (signed subtraction, enforced in agent)
```

Positive gap = management more bullish than media coverage (potential overconfidence).
Negative gap = management more conservative than coverage (potential upside surprise).

The agent also stores up to 3 article URLs per quarter back into `data_sources[quarter]["sentiment_article_urls"]`, which the sentiment tab uses to display clickable source links.

**Writes to state:** `sentiment_analyses: List[SentimentAnalysis]`, `data_sources` (updated with `sentiment_article_urls`)

---

### Node 8 — `analyze_stock_movement`
**File:** `agents/analyze_stock_movement.py`
**LLM:** GPT-4o-mini via `with_structured_output`

For each quarter:
1. Identifies the earnings release date via Polygon news search
2. Fetches closing prices for the day before, day of, and day after earnings from `raw_prices`
3. Computes `swing_pct = (price_t+1 − price_t−1) / price_t−1 × 100`
4. Retrieves earnings-day news from Qdrant or a targeted Tavily search
5. Asks the LLM to generate a 2–3 sentence narrative explanation of the price movement

**Writes to state:** `stock_movements: List[StockMovement]`

---

### Node 9 — `generate_outlook`
**File:** `agents/generate_outlook.py`
**LLM:** GPT-4o (temperature 0.2) via `with_structured_output(Outlook)`

Performs **live Tavily searches** (no cache) for current industry trends, competitive landscape, and company-specific risks and opportunities. Combines this with:
- Summarized credibility scores across all quarters
- Summarized sentiment gap trend

Generates a `bull_case` (3–5 bullets) and `bear_case` (3–5 bullets), incorporating:
- High-credibility quarters as management reliability evidence (bull)
- Low-credibility quarters and large positive sentiment gaps as overconfidence evidence (bear)

**Writes to state:** `outlook: Outlook`, `company_name`

---

### Node 10 — `critique_analysis`
**File:** `agents/critique_analysis.py`
**LLM:** GPT-4o via `with_structured_output`

Two-layer audit:

1. **Rule-based checks** (always run, no LLM required):
   - Missing transcript → HIGH severity note
   - Missing 10-K/10-Q → HIGH severity note
   - High conviction (>75) + low guidance (<40) → MEDIUM ("overconfident management")
   - Large positive sentiment gap (≥0.75) → MEDIUM ("management significantly more bullish than market/media coverage")

2. **LLM audit:** Reviews score consistency, flags empty source excerpts with non-zero scores, and assigns an `overall_reliability` rating of `high`, `medium`, or `low`.

**Writes to state:** `critique: Critique`

---

### Node 11 — `format_output`
**File:** `agents/format_output.py`
**LLM:** None — pure serialization

Calls `.model_dump()` on all Pydantic objects recursively, converting everything to JSON-serializable Python dicts. Stores the result in `_formatted_results` within the state update, which `sidebar.py`'s queue drain picks up and writes to `st.session_state["results"]`.

**Writes to state:** `status_message = "complete"`, `_formatted_results`

---

## Data Flow

```
User Input (ticker, n_quarters)
          │
          ▼
    parse_input
          │
          ▼
┌─────────────────────────────────────────────────────────┐
│                     retrieve_data                       │
│                                                         │
│  Polygon ──────────────────────────┐                    │
│  (OHLCV, financials, news, 10-Q)   │                    │
│                                    ▼                    │
│  SEC EDGAR ────────────────► chunk + embed              │
│  (10-K, 10-Q fallback)             │                    │
│                                    ▼                    │
│  Tavily ───────────────────► Qdrant upsert              │
│  (transcripts, analyst,            │  (with dedup)      │
│   earnings news)                   │                    │
│                                    ▼                    │
│                        Qdrant collection:               │
│                        "mgmt_credibility"               │
│                         filtered by:                    │
│                         ticker / quarter /              │
│                         doc_type / section              │
└─────────────────────────────────────────────────────────┘
          │
          ▼
   analyze_guidance ──── Qdrant similarity search
   (prior-quarter prepared_remarks + current financials)
          │
          ▼
   analyze_transparency ── Qdrant similarity search
   (transcript qa section)
          │
          ▼
   analyze_conviction ──── Qdrant similarity search
   (transcript prepared_remarks + qa)
          │
     ┌────┴────┐
     ▼         ▼
compute_    analyze_
credibility  sentiment ──── Qdrant similarity search + Tavily live search
(weighted    (mgmt remarks  (prepared_remarks vs post-earnings
 formula)     vs market/    media coverage: WSJ, FT, CNBC,
              media)        Reuters, MarketWatch — 3-day window)
     │         │
     └────┬────┘
          ▼
   analyze_stock_movement
   (raw_prices from state + Tavily earnings news)
          │
          ▼
   generate_outlook
   (credibility + sentiment summaries + live Tavily search)
          │
          ▼
   critique_analysis
   (rule-based + LLM audit of all scores)
          │
          ▼
   format_output
   (Pydantic → JSON dicts → st.session_state)
          │
          ▼
      Streamlit UI
      (6 tabs + critique panel)
```

---

## Qdrant Schema

| Field | Type | Description |
|---|---|---|
| `ticker` | string | Stock ticker, e.g., `"AAPL"` |
| `quarter` | string | Quarter label, e.g., `"Q1_2024"` |
| `doc_type` | string | `"10-K"` / `"10-Q"` / `"transcript"` / `"news"` |
| `section` | string | `"prepared_remarks"` / `"qa"` / `"financials"` / `"risk_factors"` / `"full"` |
| `date` | string | ISO date of the source document |
| `chunk_index` | integer | Position of this chunk within the source document |
| `text` | string | The raw chunk text |

- **Collection:** `mgmt_credibility`
- **Embedding model:** `text-embedding-3-small` (1536 dimensions)
- **Distance metric:** Cosine similarity
- **Chunk size:** ~512 tokens (2000 chars), 64-token (256 char) overlap
- **Deduplication key:** MD5 hash of `ticker|quarter|doc_type|section|chunk_index`

---

## Data Source Hierarchy

| Data Type | Primary | Secondary | Tertiary |
|---|---|---|---|
| 10-K / 10-Q text | Polygon financials | SEC EDGAR full-text | yfinance |
| Earnings transcripts | Tavily web search | FMP API (free tier) | Seeking Alpha scrape |
| Analyst estimates | Polygon financials | Tavily web search | yfinance |
| Stock OHLCV | Polygon aggregates | — | — |
| Earnings-day news | Qdrant (indexed) | Tavily web search | — |
| Post-earnings media coverage | Tavily live search (WSJ, FT, CNBC, Reuters, MarketWatch) — 3-day window | — | — |
| Industry / competitive context | Tavily live search | — | — |

---

## Pydantic Output Schemas

Each agent produces a typed Pydantic object using `llm.with_structured_output(Schema)`:

| Schema | Produced by | Key Fields |
|---|---|---|
| `GuidanceScore` | `analyze_guidance` | `score`, `items: List[GuidanceItem]`, `reasoning`, `source_excerpts` |
| `GuidanceItem` | (part of above) | `metric_name`, `management_estimate`, `actual_result`, `met_missed_exceeded`, `weight` |
| `TransparencyScore` | `analyze_transparency` | `score`, `evasion_count`, `jargon_density`, `pivot_count`, `source_excerpts` |
| `ConvictionScore` | `analyze_conviction` | `score`, `hedging_phrases`, `confident_phrases`, `source_excerpts` |
| `CredibilityScore` | `compute_credibility` | `weighted_score`, `guidance_score`, `transparency_score`, `conviction_score` |
| `SentimentAnalysis` | `analyze_sentiment` | `management_sentiment`, `market_sentiment`, `gap`, `management_summary`, `media_summary`, `media_sources_found`, `reasoning` |
| `StockMovement` | `analyze_stock_movement` | `earnings_date`, `price_t_minus_1`, `price_t_plus_1`, `swing_pct`, `explanation` |
| `Outlook` | `generate_outlook` | `bull_case`, `bear_case`, `risks`, `opportunities`, `credibility_factor` |
| `Critique` | `critique_analysis` | `notes: List[CritiqueNote]`, `overall_reliability` |

---

## Streamlit Threading Model

LangGraph workflows are long-running and cannot block Streamlit's main thread. The following pattern is used:

```
Main thread (Streamlit)          Background thread (LangGraph)
─────────────────────            ───────────────────────────────
render_sidebar()
  │
  └─ on "Analyze" click:
     start_workflow()
       ├─ creates queue.Queue
       ├─ creates threading.Event (stop)
       ├─ creates threading.Event (pause)
       └─ starts daemon thread ──────────► _run_workflow()
                                              │
st.rerun() every 0.5s                        ├─ graph.stream(state)
  │                                          │    for each node update:
  └─ drain_queue()                           │      check stop_event
       reads queue events ◄──────────────────┤      check pause_event (blocks)
       updates session_state                 │      put(event) → queue
       triggers progress display             │
                                             └─ put({"type": "done"})
```

- **Stop:** Sets `threading.Event`, background thread exits its stream loop on next iteration
- **Pause:** Sets a separate `threading.Event`; background thread spins on `time.sleep(0.2)` until the event is cleared
- **Results:** `format_output` node puts `_formatted_results` in state; the queue drain picks it up and writes to `st.session_state["results"]`

---

## LLM Usage by Node

| Node | Model | Rationale |
|---|---|---|
| `analyze_guidance` | GPT-4o | Complex multi-metric comparison requiring strong reasoning |
| `analyze_transparency` | GPT-4o | Nuanced linguistic analysis of evasion patterns |
| `analyze_conviction` | GPT-4o | Subtle tone detection across long text |
| `analyze_sentiment` | GPT-4o-mini | Sentiment scoring from management remarks + media coverage |
| `analyze_stock_movement` | GPT-4o-mini | Simpler narrative generation; cost-optimized |
| `generate_outlook` | GPT-4o (temp 0.2) | Creative synthesis; slight temperature for varied prose |
| `critique_analysis` | GPT-4o-mini | Critical reasoning about consistency |
| `compute_credibility` | None | Pure arithmetic |
| `parse_input` | None | Pure string manipulation |
| `retrieve_data` | None | API calls and Qdrant indexing |
| `format_output` | None | Pure serialization |

---

## UI Features

### Fiscal Quarter Annotations (`ui/quarter_utils.py`)

`fmt_quarter(quarter, stock_movements)` converts internal quarter labels (`Q3_2025`) into human-readable calendar annotations (e.g., `Q3 FY2025 · Jul–Sep 2025`). It derives the fiscal period-end month from the earnings date stored in `stock_movements` (earnings date − 35 days ≈ quarter-end month). Used in all tab summary tables and per-quarter expander headers.

### Credibility Trend Chart (`ui/charts.py → credibility_trend_chart()`)

A Plotly line + markers chart showing the credibility score across quarters chronologically. Marker colors follow unified thresholds (🟢 ≥75 / 🟡 50–74 / 🔴 <50). Reference lines at y=75 and y=50 provide visual anchors. Score values are annotated above each marker. Displayed in the Overview tab replacing the previous per-quarter bullet list.

### Holistic "What This Means for Investors" Bullets

Each analysis tab generates 3–5 Axios-style `@st.cache_data` LLM bullets (GPT-4o-mini) analyzing multi-quarter *patterns* rather than single-quarter data points. Applied in:
- **Financials tab** — guidance accuracy trend, beat/miss patterns
- **Transparency tab** — communication style evolution across quarters
- **Sentiment tab** — gap direction, overconfidence / sandbagging signals
- **Stock Movement tab** — earnings reaction patterns, credibility-price relationship

### Methodology Expanders

Each tab includes a collapsible `ℹ️ How is [metric] calculated?` expander with a structured table explaining scoring rubric, thresholds, and color coding. Unified score color thresholds: 🟢 ≥75 / 🟡 50–74 / 🔴 <50.

### Sentiment Gap Color Thresholds (Unified)

| Gap | Color | Signal |
|---|---|---|
| ≥ +0.75 | 🔴 | Management significantly more bullish — potential overconfidence |
| +0.25 to +0.74 | 🟡 | Slightly more optimistic — monitor guidance accuracy |
| −0.24 to +0.24 | 🟢 | Broadly aligned — healthy signal |
| ≤ −0.25 | 🔵 | Management more conservative — potential sandbagging / upside risk |

Applied consistently in: `tab_overview.py`, `tab_sentiment.py`, `agents/critique_analysis.py`.

### Earnings Day Intraday Badge

The Stock Movement tab's per-quarter expander shows an intraday % metric (`(price_t0 − price_t−1) / price_t−1 × 100`) on the earnings day close vs. day-before close, in addition to the existing 3-day swing.

### Article Source Links

The Sentiment tab displays up to 3 clickable source links per quarter from the post-earnings media coverage used to compute `market_sentiment`. URLs are stored by `agents/analyze_sentiment.py` in `data_sources[quarter]["sentiment_article_urls"]` and retrieved for display in the UI.
