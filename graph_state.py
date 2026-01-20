# from typing import TypedDict, List, Dict, Any

# class RAGState(TypedDict):
#     user_query: str
#     sub_queries: List[str]
#     routing: Dict[str, str]
#     retrieved_docs: Dict[str, List[Any]]
#     context: str
#     final_answer: Dict[str, Any]


from typing import TypedDict, List, Dict
from agents import classify_domains_batch


class RAGState(TypedDict):
    question: str
    sub_queries: List[dict]
    routing: Dict[str, str]
    retrieved_contexts: List[str]
    context: str
