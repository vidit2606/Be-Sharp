from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Any, Dict, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class MetStatus(str, Enum):
    exceeded = "exceeded"
    met = "met"
    missed = "missed"
    unavailable = "unavailable"


class ReliabilityRating(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class Severity(str, Enum):
    high = "high"
    medium = "medium"
    low = "low"


class DocType(str, Enum):
    filing_10k = "10-K"
    filing_10q = "10-Q"
    transcript = "transcript"
    analyst_report = "analyst_report"
    news = "news"


class Section(str, Enum):
    prepared_remarks = "prepared_remarks"
    qa = "qa"
    financials = "financials"
    risk_factors = "risk_factors"
    full = "full"


# ---------------------------------------------------------------------------
# Pydantic output schemas (used with with_structured_output)
# ---------------------------------------------------------------------------

class GuidanceItem(BaseModel):
    metric_name: str = Field(description="Name of the financial metric (e.g., 'Revenue', 'EPS')")
    management_estimate: Optional[str] = Field(None, description="Management's forward-looking estimate from Benzinga/Polygon guidance API or transcript")
    analyst_consensus: Optional[str] = Field(None, description="Analyst consensus estimate")
    actual_result: Optional[str] = Field(None, description="Actual reported result")
    met_missed_exceeded: MetStatus = Field(description="Whether guidance was met, missed, or exceeded")
    explanation: str = Field(description="Brief explanation of the comparison")
    weight: float = Field(default=1.0, description="Scoring weight — always 1.0 (equal weighting across the three primary scored metrics)")
    is_scored: bool = Field(
        default=True,
        description=(
            "True if this metric is one of the THREE primary scored metrics: EPS, Revenue, "
            "and the single best-available profitability metric (Net Income > Operating Income > EBITDA > Gross Margin). "
            "False for all supplemental/additional metrics, which appear in the analysis section only."
        ),
    )


class GuidanceScore(BaseModel):
    quarter: str = Field(description="Quarter label e.g. Q1_2024")
    score: float = Field(description="Guidance accuracy score 0-100")
    items: List[GuidanceItem] = Field(default_factory=list)
    reasoning: str = Field(description="Overall reasoning for the score")
    source_excerpts: List[str] = Field(default_factory=list, description="Relevant source text snippets")


class TransparencyScore(BaseModel):
    quarter: str
    score: float = Field(description="Transparency score 0-100")
    evasion_count: int = Field(description="Number of identified evasive responses")
    jargon_density: float = Field(description="Ratio of jargon tokens to total tokens, 0-1")
    pivot_count: int = Field(description="Number of topic pivots detected")
    jargon_phrases: List[str] = Field(
        default_factory=list,
        description="All detected jargon/boilerplate phrases verbatim from the Q&A text",
    )
    reasoning: str
    source_excerpts: List[str] = Field(default_factory=list)


class ConvictionScore(BaseModel):
    quarter: str
    score: float = Field(description="Conviction score 0-100")
    hedging_phrases: List[str] = Field(default_factory=list, description="Detected low-conviction phrases")
    confident_phrases: List[str] = Field(default_factory=list, description="Detected high-conviction phrases")
    reasoning: str
    source_excerpts: List[str] = Field(default_factory=list)


class CredibilityScore(BaseModel):
    quarter: str
    guidance_score: float
    transparency_score: Optional[float] = None
    conviction_score: Optional[float] = None
    weighted_score: float = Field(description="Weighted composite score 0-100")
    reasoning: str


class SentimentScore(BaseModel):
    score: float = Field(description="Sentiment score from -1 (very negative) to 1 (very positive)")


class SentimentAnalysis(BaseModel):
    quarter: str
    management_sentiment: Optional[float] = Field(None, description="Management tone score -1 to 1")
    market_sentiment: Optional[float] = Field(
        None,
        description="Aggregate sentiment score of post-earnings media coverage from WSJ, FT, CNBC, Reuters, MarketWatch (-1 to +1)",
    )
    gap: Optional[float] = Field(
        None,
        description="management_sentiment minus market_sentiment",
    )
    reasoning: str
    source_excerpts: List[str] = Field(default_factory=list)
    management_excerpts: List[str] = Field(
        default_factory=list,
        description="Key excerpts from management prepared remarks",
    )
    media_excerpts: List[str] = Field(
        default_factory=list,
        description="Key excerpts from post-earnings media coverage (WSJ, FT, CNBC, Reuters, MarketWatch)",
    )
    media_sources_found: List[str] = Field(
        default_factory=list,
        description="List of article URLs or source names scraped for this quarter's media sentiment",
    )
    management_summary: List[str] = Field(
        default_factory=list,
        description="3-5 Axios-style bullets summarizing management tone and key themes",
    )
    media_summary: List[str] = Field(
        default_factory=list,
        description="3-5 Axios-style bullets on media/market coverage reception with source URLs",
    )


class StockMovement(BaseModel):
    quarter: str
    earnings_date: str = Field(description="ISO date of earnings release")
    price_t_minus_1: Optional[float] = Field(None, description="Closing price day before earnings")
    price_t0: Optional[float] = Field(None, description="Closing price on earnings day")
    price_t_plus_1: Optional[float] = Field(None, description="Closing price day after earnings")
    swing_pct: Optional[float] = Field(None, description="(t+1 - t-1) / t-1 as a percentage")
    explanation: str


class CritiqueNote(BaseModel):
    quarter: str
    issue: str
    severity: Severity


class Critique(BaseModel):
    notes: List[CritiqueNote] = Field(default_factory=list)
    overall_reliability: ReliabilityRating


class RiskItem(BaseModel):
    description: str = Field(description="Risk or opportunity description (1-2 sentences, plain English)")
    likelihood: float = Field(
        description="Probability 0.0–1.0 this materializes in next 4 quarters. "
                    "0.9=near-certain, 0.7=likely, 0.5=coin-flip, 0.3=unlikely, 0.1=tail-risk"
    )
    impact: float = Field(
        description="Magnitude 0.0–1.0 of effect on stock/earnings if it materializes. "
                    "0.9=transformative(>20%), 0.7=significant(10-20%), 0.5=moderate(5-10%), "
                    "0.3=minor(2-5%), 0.1=negligible(<2%)"
    )


class Outlook(BaseModel):
    bull_case: List[str] = Field(description="3-5 bullet points for the bull case")
    bear_case: List[str] = Field(description="3-5 bullet points for the bear case")
    credibility_factor: str = Field(description="How credibility score informs outlook")
    sentiment_factor: str = Field(description="How sentiment gap informs outlook")
    risks: List[RiskItem] = Field(default_factory=list)
    opportunities: List[RiskItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LangGraph state schema
# ---------------------------------------------------------------------------

class AnalysisState(TypedDict, total=False):
    ticker: str
    company_name: str
    quarters: List[str]                       # ["Q1_2024", "Q2_2024", ...]
    raw_filings: Dict[str, Any]               # {quarter: {doc_type: text}}
    raw_transcripts: Dict[str, Optional[str]] # {quarter: text | None}
    raw_prices: Dict[str, Any]                # {quarter: {date: ohlcv}}
    raw_analyst_estimates: Dict[str, Any]     # {quarter: estimates_dict}
    guidance_scores: List[GuidanceScore]
    transparency_scores: List[TransparencyScore]
    conviction_scores: List[ConvictionScore]
    credibility_scores: List[CredibilityScore]
    sentiment_analyses: List[SentimentAnalysis]
    stock_movements: List[StockMovement]
    outlook: Optional[Outlook]
    critique: Optional[Critique]
    data_sources: Dict[str, Dict[str, str]]   # {quarter: {doc_type: "retrieved"|"estimated"|"missing"}}
    # Annotated with a "last write wins" reducer so parallel nodes (compute_credibility
    # and analyze_sentiment) can both update this field without a conflict error.
    status_message: Annotated[str, lambda a, b: b]
    # Serialized output from format_output node — must be declared here so LangGraph
    # does not drop it when merging node output into state.
    _formatted_results: Optional[Dict[str, Any]]
