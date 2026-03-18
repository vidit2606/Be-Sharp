# B# BeyondNumbers — Deck Content Brief
**Course:** BUSN 30135 — AI and Financial Information
**Team:** [DATA NEEDED: List all team member names]
**Date:** March 2026

---

## MAIN DECK

---

### Slide 1: Title

**Product Name:** B# BeyondNumbers
**Tagline:** "Beyond the numbers. Into the signal."
**Subtitle:** AI-powered earnings credibility scoring for retail investors
**Team Members:** [DATA NEEDED]
**Date:** March 2026

---

### Slide 2: The Problem ★ [MOST IMPORTANT]

**Headline:** All the information exists — but processing it rigorously takes more time than most retail investors have

**The real gap isn't access. It's capacity.**

A diligent retail investor *can* read every earnings call transcript, cross-reference management guidance against reported actuals, scan post-earnings coverage on WSJ and CNBC, and track how tone has shifted quarter over quarter. The information is public. But doing this thoroughly for even one stock takes hours — and institutional investors do it full-time, with teams of analysts and dedicated tools.

**What makes this hard at scale:**
- An earnings call transcript runs 60–90 minutes of dense language with no scoring framework — reading it once tells you little without a consistent rubric applied across multiple quarters
- Cross-referencing what management *said* last quarter against what they *reported* this quarter requires pulling SEC filings, matching metrics, and doing the math — tedious by hand, easy to miss
- Understanding how the market reacted requires scanning dozens of news sources (WSJ, FT, CNBC, Reuters) right after earnings — a task that takes 30–60 minutes per stock
- Without multi-quarter tracking, a single confident earnings call is indistinguishable from a consistently credible management team
- Institutional investors automate all of this; retail investors largely don't have that option

**Market Context:**
- Over 10,000 earnings calls are held per year for US-listed companies
- [DATA NEEDED — suggested starting point: the financial analytics / investment research market was valued at ~$8.3B in 2023, growing at 12% CAGR (MarketsandMarkets, 2024); verify and use a more specific figure if available]
- ~58M US households own equities (FINRA, 2023); approximately 20M actively research individual stocks

**Suggested Visual:** A side-by-side showing what a retail investor would have to do manually (list of steps, time estimates) vs. what the app does automatically in 2 minutes

---

### Slide 3: The Solution + Target Customer ★ [MOST IMPORTANT]

**Who It's For:** Active retail investors — individuals who manage their own stock portfolios and want to make more informed decisions around earnings without spending hours doing it

**The Core Insight:** This isn't about giving retail investors information they can't otherwise get — it's about giving them the processing capacity they don't otherwise have. Everything the app does, a sufficiently motivated investor could do manually. The app just does it consistently, systematically, and in minutes instead of hours.

**Why They'll Use It:**
- The institutional edge isn't private data — it's dedicated analysts running systematic frameworks on every earnings call; our app gives retail investors that same rigor
- Multi-quarter tracking is the real value: one earnings call is noise, a four-quarter trend in credibility is signal
- Consistency matters: a human reading transcripts applies a different mental standard each time; the app applies the same rubric every quarter, making comparisons meaningful

**What It Does:**
Enter a stock ticker and number of quarters. The app:
1. Retrieves SEC filings, earnings call transcripts, and stock price data
2. Scores three dimensions of management communication per quarter: Guidance Accuracy, Transparency, and Conviction
3. Computes a composite **B# Credibility Score (0–100)** — Guidance 50%, Transparency 25%, Conviction 25%
4. Analyzes **market/media sentiment** — scrapes post-earnings coverage from WSJ, Financial Times, CNBC, and Reuters via Tavily to measure how the market reacted to management's messaging, and surfaces the gap between what management said and how the market responded
5. Explains stock price swings around each earnings date
6. Generates an AI-sourced bull case and bear case grounded in the credibility data

**Before / After:**
- Before: 2–3 hours per stock per quarter — reading transcript, cross-referencing guidance, scanning news coverage — with no consistent framework and no historical comparison
- After: A structured credibility verdict with full evidence trail in ~2 minutes, comparable across quarters

**Suggested Visual:** Before/After two-column layout similar to the example deck's "Without / With" slide

---

### Slide 4: Product Demo

**User Flow (what the user sees):**
1. Enter a ticker in the sidebar (e.g., AAPL, NVDA, META)
2. Set number of quarters to analyze (1–12)
3. Click "Analyze" — progress bar advances through 11 AI agents (~2–5 minutes)
4. Navigate six output tabs:
   - **Overview:** Overall B# credibility gauge, sub-score breakdown (Guidance/Transparency/Conviction), per-quarter credibility trend line chart, management vs. market/media sentiment gap summary, and LLM-generated investor takeaways
   - **Financials:** Quarter-by-quarter guidance vs. actual vs. analyst consensus, color-coded by outcome (beat/miss/met); holistic "What This Means for Investors" bullets from multi-quarter patterns
   - **Transparency:** Evasion count, jargon density, pivot count, Q&A excerpts with flagged phrases; holistic investor takeaways on communication style trends
   - **Sentiment:** Management tone vs. market/media reaction (WSJ, FT, CNBC, Reuters, MarketWatch) — sentiment gap, clickable source links, and holistic investor takeaways
   - **Stock Movement:** Candlestick chart annotated with earnings dates, intraday and 3-day swing %, narrative explanation per quarter, and holistic "What This Means for Investors" bullets on earnings reaction patterns
   - **Outlook:** Bull case / bear case side-by-side, risk and opportunity matrix

**Suggested Visual:** Screenshot of the Overview tab showing credibility gauge + sub-score breakdown for a recognizable stock (e.g., NVDA over 4 quarters)

---

### Slide 5: Competitive Differentiation

**Headline:** The only tool that combines multi-quarter guidance accuracy, transparency, and sentiment gap in a single credibility score for retail investors

| Feature | Our Tool | Bloomberg Terminal | Seeking Alpha | Sentieo / Visible Alpha | ChatGPT |
|---|---|---|---|---|---|
| Guidance accuracy scoring (vs. actuals) | Yes | Limited | No | Partial | No |
| Communication transparency scoring | Yes | No | No | No | No |
| Conviction / hedging language scoring | Yes | No | No | No | No |
| Multi-quarter credibility trend | Yes | Manual | No | Yes (manual) | No |
| Management vs. market/media sentiment gap | Yes | No | No | No | No |
| Built for retail investors | Yes | No (institutional) | Yes | No (institutional) | Yes |
| Automated from public data, no subscription | Yes | No | No | No | No |

**Why ChatGPT isn't a substitute:**
- No persistent memory across quarters
- Unreliable sourcing of earnings call transcripts
- No structured, repeatable scoring methodology
- Produces inconsistent results — not auditable

**Our Novelty:** The synthesis of guidance accuracy + communication style + market/media sentiment gap, tracked over time with a consistent scoring rubric and an automated critique layer, does not exist in any retail-accessible product. Crucially, every data source used is free and public — no institutional subscriptions required.

---

### Slide 6: Roadmap + Monetization

**Near-Term Features:**
- Email alerts when a stock's credibility score drops significantly before earnings
- Coverage expansion: small-cap stocks with sparse transcript availability
- Sector benchmarking — compare a company's score against its industry peers

**Monetization (Freemium):**
- Free tier: Single-quarter analysis, 3 tickers/month
- Paid tier: Multi-quarter depth, unlimited tickers, export to CSV
- [DATA NEEDED — suggested pricing anchor: Seeking Alpha Premium is ~$240/yr; Koyfin is $39/mo — position ours at $10–15/mo or $99/yr]

---

## APPENDIX

---

### Appendix A: Technical Architecture

**11-node LangGraph workflow** orchestrated as a directed acyclic graph:

| Node | What It Does | Model |
|---|---|---|
| Parse Input | Validate ticker, generate quarter labels | None |
| Retrieve Data | Fetch SEC filings, transcripts, prices, estimates; index into Qdrant | None |
| Analyze Guidance | Compare prior-quarter guidance to current actuals | GPT-4o |
| Analyze Transparency | Score Q&A evasiveness and jargon density | GPT-4o |
| Analyze Conviction | Detect hedging vs. confident language | GPT-4o |
| Compute Credibility *(parallel)* | Weighted composite score | None |
| Analyze Sentiment *(parallel)* | Management tone vs. market/media sentiment — scrapes WSJ, FT, CNBC, Reuters, MarketWatch via Tavily for post-earnings coverage; computes signed sentiment gap; stores article URLs | GPT-4o-mini |
| Analyze Stock Movement | 3-day price swing around earnings, narrative explanation | GPT-4o-mini |
| Generate Outlook | Bull/bear case via live web research | GPT-4o |
| Critique Analysis | Rule-based + LLM audit of score consistency and data gaps | GPT-4o |
| Format Output | Serialize results for Streamlit UI | None |

**B# Credibility Score Formula:**
```
Credibility = Guidance × 50% + Transparency × 25% + Conviction × 25%
```
Weights are tunable constants; missing component scores are redistributed proportionally.

**Tech Stack:** OpenAI GPT-4o / GPT-4o-mini · LangGraph · Qdrant (vector store) · Polygon.io · SEC EDGAR · Tavily · Streamlit · Plotly

**Data Source Hierarchy:**
- Earnings transcripts: Tavily → FMP API → Seeking Alpha (fallback chain)
- SEC filings: Polygon → SEC EDGAR full-text search
- Stock prices: Polygon.io exclusively
- Analyst estimates (for guidance comparison): Polygon → Tavily
- Market/media sentiment: Tavily web search targeting WSJ, Financial Times, CNBC, Reuters, MarketWatch — post-earnings coverage scraped within a 3-day window around each earnings date

---

### Appendix B: Full Competitive Comparison

Expand Slide 5 table with additional competitors:
[DATA NEEDED: Add Aiera, Tegus, Koyfin, GuruFocus, Refinitiv / LSEG — confirm which of these offer any form of guidance accuracy or management communication analysis]

---

### Appendix C: TAM Breakdown

[DATA NEEDED — suggested framework:]
- **SAM (Serviceable):** ~20M active US retail investors who research individual stocks (FINRA 2023)
- **Target segment:** Subset who pay for research tools — estimate 5–10% = ~1–2M potential users
- **Revenue potential:** 1% penetration at $10/mo = ~$1.2M–$2.4M ARR at steady state
- **Broader market:** Investment research SaaS / financial analytics — ~$8.3B globally, 12% CAGR
- [Cross-reference with a third-party source: Grand View Research, MarketsandMarkets, or IBISWorld]

---

### Appendix D: Product Limitations & Customer Objections

| Objection | Response |
|---|---|
| Transcripts aren't always publicly available | 3-source fallback chain (Tavily → FMP → Seeking Alpha). If unavailable, scores are flagged "Insufficient data" — nothing is fabricated. Critique Panel shows every data gap explicitly. |
| Is the scoring methodology validated? | [DATA NEEDED: Run a backtest — do higher credibility scores correlate with better forward stock returns? Even a simple correlation on 10–20 companies would be compelling here.] |
| What about international or small-cap companies? | Current scope: US-listed companies with SEC filings. International and small-cap are on the roadmap. |
| Couldn't I just read the transcript and scan the news myself? | Yes — and that's exactly the point. The app doesn't do anything a diligent retail investor couldn't do. It just does it ~40× faster, applies a consistent framework every time, and tracks it across multiple quarters so you can spot trends rather than reacting to a single data point. |
| Can management game the scores? | Guidance accuracy scores are based on reported financial actuals vs. prior guidance — gaming would require falsifying SEC filings. Transparency and conviction scores are based on linguistic analysis that cannot be easily reverse-engineered in real time. |
| What if the LLM is wrong? | The Critique Panel audits every quarter for score inconsistencies and flags high-severity issues (e.g., high conviction + low guidance accuracy = overconfident management). Users can inspect source excerpts that drove each score. |
