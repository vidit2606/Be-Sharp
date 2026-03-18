"""LangGraph StateGraph — orchestrates all 11 agent nodes."""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agents import (
    analyze_conviction,
    analyze_guidance,
    analyze_sentiment,
    analyze_stock_movement,
    compute_credibility,
    critique_analysis,
    format_output,
    generate_outlook,
    parse_input,
    retrieve_data,
    analyze_transparency,
)
from schemas.models import AnalysisState


def build_graph():
    """
    Graph topology:
      parse_input
        → retrieve_data
        → analyze_guidance
        → analyze_transparency
        → analyze_conviction
        → [compute_credibility, analyze_sentiment]  ← parallel fan-out
        → analyze_stock_movement                    ← fan-in (waits for both)
        → generate_outlook
        → critique_analysis
        → format_output
        → END
    """
    graph = StateGraph(AnalysisState)

    # Register all nodes
    graph.add_node("parse_input", parse_input.run)
    graph.add_node("retrieve_data", retrieve_data.run)
    graph.add_node("analyze_guidance", analyze_guidance.run)
    graph.add_node("analyze_transparency", analyze_transparency.run)
    graph.add_node("analyze_conviction", analyze_conviction.run)
    graph.add_node("compute_credibility", compute_credibility.run)
    graph.add_node("analyze_sentiment", analyze_sentiment.run)
    graph.add_node("analyze_stock_movement", analyze_stock_movement.run)
    graph.add_node("generate_outlook", generate_outlook.run)
    graph.add_node("critique_analysis", critique_analysis.run)
    graph.add_node("format_output", format_output.run)

    # Sequential edges
    graph.add_edge(START, "parse_input")
    graph.add_edge("parse_input", "retrieve_data")
    graph.add_edge("retrieve_data", "analyze_guidance")
    graph.add_edge("analyze_guidance", "analyze_transparency")
    graph.add_edge("analyze_transparency", "analyze_conviction")

    # Parallel fan-out: analyze_conviction → {compute_credibility, analyze_sentiment}
    graph.add_edge("analyze_conviction", "compute_credibility")
    graph.add_edge("analyze_conviction", "analyze_sentiment")

    # Fan-in: both parallel nodes → analyze_stock_movement
    graph.add_edge("compute_credibility", "analyze_stock_movement")
    graph.add_edge("analyze_sentiment", "analyze_stock_movement")

    # Resume sequential
    graph.add_edge("analyze_stock_movement", "generate_outlook")
    graph.add_edge("generate_outlook", "critique_analysis")
    graph.add_edge("critique_analysis", "format_output")
    graph.add_edge("format_output", END)

    return graph.compile()


# Node labels for progress display (in execution order)
NODE_LABELS = [
    ("parse_input", "Parsing input"),
    ("retrieve_data", "Retrieving data"),
    ("analyze_guidance", "Analyzing guidance accuracy"),
    ("analyze_transparency", "Analyzing transparency"),
    ("analyze_conviction", "Analyzing conviction"),
    ("compute_credibility", "Computing credibility scores"),
    ("analyze_sentiment", "Analyzing sentiment"),
    ("analyze_stock_movement", "Analyzing stock movements"),
    ("generate_outlook", "Generating outlook"),
    ("critique_analysis", "Running critique audit"),
    ("format_output", "Formatting output"),
]

TOTAL_NODES = len(NODE_LABELS)


if __name__ == "__main__":
    from langchain_core.messages import HumanMessage
    graph = build_graph()
    print("Graph compiled successfully.")
    print("Nodes:", list(graph.nodes))
