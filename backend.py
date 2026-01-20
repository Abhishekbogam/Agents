import os
import json
from typing import List
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain.document_loaders import PyPDFLoader, TextLoader
from rag_utils import ingest_documents, get_retriever
from sentence_transformers import CrossEncoder
from agents import decompose_query, classify_domain
from rag_utils import get_retriever, ingest_documents



# API keys
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found. Please set it in the .env file.")

_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker


app = FastAPI(title="RAG GenAI Backend", version="1.0.0")

#upload API
from typing import Optional
from ingestion_router import split_docs_by_domain
from rag_utils import ingest_documents

@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    domain: Optional[str] = "common"  # backward compatibility only
):
    documents = []

    for file in files:
        folder = f"data/uploads/{domain}"
        os.makedirs(folder, exist_ok=True)
        file_path = f"{folder}/{file.filename}"

        with open(file_path, "wb") as f:
            f.write(await file.read())

        loader = (
            PyPDFLoader(file_path)
            if file.filename.endswith(".pdf")
            else TextLoader(file_path)
        )

        loaded_docs = loader.load()
        documents.extend(loaded_docs)

    # ✅ SINGLE SOURCE OF TRUTH
    grouped_docs = split_docs_by_domain(documents)

    for d, docs in grouped_docs.items():
        if docs:
            ingest_documents(docs, d)

    return {
        "status": "success",
        "domains_ingested": {k: len(v) for k, v in grouped_docs.items()}
    }


# Prompt (JSON Structured Output)
PROMPT = PromptTemplate.from_template(
    """
You are a technical assistant using retrieval-augmented generation.

Answer the question primarily using the provided context.

If the context is insufficient AND the question is within the same technical domain:
- You MAY use limited general technical knowledge.
- Clearly state this in the summary.
- Do NOT fabricate document-specific facts.

Return the answer STRICTLY in the following JSON format.
Do NOT add any text outside JSON.

JSON SCHEMA:
{{
  "summary": "string",
  "bullet_points": ["string"],
  "table": {{
    "headers": ["string"],
    "rows": [["string"]]
  }}
}}

RULES:
- summary is mandatory.
- bullet_points must be empty list if not applicable.
- table.headers and table.rows must be empty if not applicable.
- Do NOT mention sources, references, authors, books, or citations.
- Do NOT use markdown.

Use the conversation context ONLY if the question refers to previous answers.

CONTEXT:
{context}

QUESTION:
{question}
"""
)


# LLM (NO STREAMING — IMPORTANT)
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    streaming=False,
    temperature=0.2,
    max_tokens=2048
)

# Query API
# ---------------- Domain & Retrieval Config ----------------
TOP_K = 5
STRICT_THRESHOLD = 1.2
DOMAIN_THRESHOLD = 3.0


from graph import build_graph

graph = build_graph()

@app.post("/query")
async def query_rag(payload: dict):
    question = payload.get("question")
    memory = payload.get("memory", "")

    if not question:
        return JSONResponse(
            status_code=400,
            content={"error": "question is required"}
        )

    # 🔑 INITIAL STATE — THIS IS THE FIX
    state = {
        "question": question,
        "sub_queries": [],
        "routing": {},
        "retrieved_contexts": [],
        "context": ""
    }

    final_state = graph.invoke(state)

    context = final_state.get("context", "")

    if not context.strip():
        return {
            "summary": "No relevant information found in the uploaded documents.",
            "bullet_points": [],
            "table": {"headers": [], "rows": []}
        }

    chain = (
        {
            "context": lambda _: context,
            "question": lambda _: question
        }
        | PROMPT
        | llm
    )

    output = chain.invoke(question).content

    try:
        return json.loads(output)
    except:
        return {
            "summary": output,
            "bullet_points": [],
            "table": {"headers": [], "rows": []}
        }
