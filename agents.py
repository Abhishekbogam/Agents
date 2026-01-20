import os
import json
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()  # <-- IMPORTANT

_llm_fast = None

def get_fast_llm():
    global _llm_fast
    if _llm_fast is None:
        _llm_fast = ChatGroq(
            model_name="llama-3.1-8b-instant",
            temperature=0,
            max_tokens=512,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
    return _llm_fast


# -------- Query Decomposer --------
DECOMPOSER_PROMPT = PromptTemplate.from_template("""
Split the following telecom question into independent, simple sub-questions.

Rules:
- Return ONLY a JSON array of strings
- Each item must be a plain natural language question
- Do NOT return objects
- Do NOT add explanations
- If the question is simple, return a single-item list

QUESTION:
{question}
""")


def decompose_query(question: str):
    llm = get_fast_llm()
    res = llm.invoke(
        DECOMPOSER_PROMPT.format(question=question)
    ).content

    try:
        return json.loads(res)
    except:
        return [question]


# -------- Domain Classifier --------
DOMAIN_PROMPT = PromptTemplate.from_template("""
You are a telecom expert.

Classify the following text STRICTLY into one domain:
- 4g
- lte
- 5g
- nr
- common

Rules:
- If text mentions 5G core, NR, gNodeB, AMF, SMF, UPF → return 5g
- If text mentions EPC, eNodeB, MME → return lte
- Return ONLY the domain word

TEXT:
{text}
""")

def classify_domain(text: str):
    llm = get_fast_llm()
    domain = llm.invoke(
        DOMAIN_PROMPT.format(text=text)
    ).content.strip().lower()

    return domain if domain in {"4g", "5g", "lte", "nr"} else "common"


# -------- Batch Domain Classifier --------
BATCH_DOMAIN_PROMPT = PromptTemplate.from_template("""
You are a telecom domain classifier.

Classify EACH question into one of the following domains:
- 4g
- 5g
- lte
- nr
- common

Return STRICT JSON only.

FORMAT:
{{
  "question 1": "domain",
  "question 2": "domain"
}}

QUESTIONS:
{questions}
""")

def classify_domains_batch(questions: list[str]) -> dict:
    """
    Classify multiple questions in ONE LLM call.
    Returns: {question: domain}
    """
    llm = get_fast_llm()

    formatted = "\n".join(f"- {q}" for q in questions)

    response = llm.invoke(
        BATCH_DOMAIN_PROMPT.format(questions=formatted)
    ).content

    try:
        parsed = json.loads(response)
    except Exception:
        parsed = {q: "common" for q in questions}

    allowed = {"4g", "5g", "lte", "nr", "common"}
    cleaned = {}

    for q in questions:
        d = parsed.get(q, "common")
        d = d.lower().strip()
        cleaned[q] = d if d in allowed else "common"

    return cleaned
