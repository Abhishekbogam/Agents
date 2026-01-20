# ingestion_router.py

import re
from typing import List
from langchain.schema import Document
from agents import classify_domain

# ---------------- Keyword Heuristics ----------------

DOMAIN_KEYWORDS = {
    "nr": [r"\bgnb\b", r"\bamf\b", r"\bsmf\b", r"\bupf\b", r"\bnr\b"],
    "lte": [r"\benodeb\b", r"\bmme\b", r"\bsgw\b", r"\bpgw\b", r"\bepc\b"],
    "4g": [r"\bepc\b", r"\blte\b"],
    "5g": [r"\b5gc\b", r"\bnetwork slicing\b"]
}


def keyword_domain(text: str):
    t = text.lower()

    # 🔥 STRONG 5G SIGNALS
    if any(k in t for k in [
        "5g", "5 g", "nr", "ng-ran", "gnodeb", "g-nodeb",
        "5gc", "amf", "smf", "upf", "sba",
        "service based architecture", "network slicing"
    ]):
        return "5g"

    # 🔥 LTE SIGNALS
    if any(k in t for k in [
        "lte", "epc", "enodeb", "e-nodeb",
        "mme", "sgw", "pgw"
    ]):
        return "lte"

    return None


# ---------------- Chunk Router ----------------

import logging
logger = logging.getLogger(__name__)

def split_docs_by_domain(docs, llm_fallback=True):
    grouped = {
        "4g": [],
        "5g": [],
        "lte": [],
        "nr": [],
        "common": []
    }

    for i, doc in enumerate(docs):
        text = doc.page_content.lower()

        domain = keyword_domain(text)

        logger.info(f"[Ingestion][Before LLM] Chunk {i} keyword_domain = {domain}")

        if domain is None and llm_fallback:
            domain = classify_domain(text)
            logger.info(f"[Ingestion][After LLM] Chunk {i} llm_domain = {domain}")

        if domain not in grouped:
            domain = "common"

        grouped[domain].append(doc)

    for d, chunks in grouped.items():
        logger.info(f"[Ingestion][FINAL] Domain={d} | Chunks={len(chunks)}")

    return grouped
