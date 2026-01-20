from agents import decompose_query, classify_domain
from rag_utils import get_retriever
import logging
from agents import classify_domains_batch

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# ---------- Node 1: Query Decomposer ----------
def query_decomposer(state):
    question = state["question"]

    raw_subqs = decompose_query(question)

    normalized = []
    for q in raw_subqs:
        if isinstance(q, str):
            normalized.append({"text": q})
        elif isinstance(q, dict) and "text" in q:
            normalized.append({"text": q["text"]})
        else:
            normalized.append({"text": str(q)})

    state["sub_queries"] = normalized
    logger.info(f"[Decomposer] Original question: {question}")
    logger.info(f"[Decomposer] Sub-queries: {normalized}")

    return state


# ---------- Node 2: Domain Router ----------
def domain_router(state):
    questions = []

    for item in state["sub_queries"]:
        q_text = item["text"]
        if isinstance(q_text, dict):
            q_text = q_text.get("text", str(q_text))
        questions.append(q_text)

    routing = {}

    batch_result = classify_domains_batch(questions)

    for q, d in batch_result.items():
        q_lower = q.lower()

        if any(x in q_lower for x in ["compare", "difference", "vs"]):
            routing[q] = ["lte", "5g", "common"]   # 🔥 FORCE MULTI-DOMAIN
        else:
            routing[q] = [d]

    state["routing"] = routing
    logger.info(f"[Router] Routing decision: {routing}")

    return state




# ---------- Node 3: Retriever ----------
def retriever_node(state):
    contexts = []

    for q_text, domains in state["routing"].items():

        for domain in domains:
            try:
                retriever = get_retriever(domain)
            except Exception:
                continue

            docs = retriever.invoke(q_text)

            unique_docs = list({
                d.page_content: d for d in docs
            }.values())[:3]

            if unique_docs:
                contexts.append(
                    f"[{domain.upper()}]\n" +
                    "\n".join(d.page_content for d in unique_docs)
                )

            logger.info(
                f"[Retriever] Sub-query='{q_text}' | Domain='{domain}' | Docs={len(unique_docs)}"
            )

    state["retrieved_contexts"] = contexts
    return state


# ---------- Node 4: Context Builder ----------
def context_builder(state):
    state["context"] = "\n\n".join(state.get("retrieved_contexts", []))
    logger.info(f"[ContextBuilder] Context length: {len(state['context'])}")

    return state
