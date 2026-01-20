from langgraph.graph import StateGraph
from langgraph.graph.state import END
from agents import classify_domains_batch

from graph_state import RAGState
from graph_nodes import (
    query_decomposer,
    domain_router,
    retriever_node,
    context_builder
)

def build_graph():
    graph = StateGraph(RAGState)

    graph.add_node("decompose", query_decomposer)
    graph.add_node("route", domain_router)
    graph.add_node("retrieve", retriever_node)
    graph.add_node("build_context", context_builder)  # <-- renamed

    graph.set_entry_point("decompose")

    graph.add_edge("decompose", "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "build_context")
    graph.add_edge("build_context", END)

    return graph.compile()
