"""Retrieval: a basic dense baseline and the advanced hybrid+rerank pipeline.

Both are exposed so the evaluation can compare them at the same fixed k.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from . import config, ingest

VALID_MODELS    = ["NS-200", "NS-220", "GL-100"]
VALID_DOC_TYPES = ["manual", "troubleshooting", "sop"]


# --------------------------------------------------------------------------- filters
def _chroma_where(filters: dict | None) -> dict | None:
    """Translate our filter dict into a Chroma `where` clause.

    A model filter also admits 'general' sections (scope, safety, traceability), because
    those apply to every model and would otherwise be filtered out of the answer.
    """
    if not filters:
        return None
    clauses = []
    if filters.get("equipment_model") in VALID_MODELS:
        clauses.append({"equipment_model": {"$in": [filters["equipment_model"], "general"]}})
    if filters.get("doc_type") in VALID_DOC_TYPES:
        clauses.append({"doc_type": {"$eq": filters["doc_type"]}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _matches(meta: dict, filters: dict | None) -> bool:
    """The same rule in plain Python, used to pre-filter the BM25 corpus."""
    if not filters:
        return True
    model = filters.get("equipment_model")
    if model in VALID_MODELS and meta.get("equipment_model") not in (model, "general"):
        return False
    doc_type = filters.get("doc_type")
    if doc_type in VALID_DOC_TYPES and meta.get("doc_type") != doc_type:
        return False
    return True


@lru_cache(maxsize=1)
def _all_documents() -> tuple[Document, ...]:
    return tuple(ingest.build_documents())


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.CROSS_ENCODER)


# --------------------------------------------------------------- query decomposition
# Pseudocode:
#     function decompose(question):
#         reply <- gemini(prompt asking for {sub_questions, filters} as JSON)
#         try:
#             data <- JsonOutputParser.parse(reply)
#             if data is not a dict: raise
#             sub_questions <- first 4 non-empty strings  (or [question])
#             filters       <- only recognised, non-null keys
#         except anything:
#             sub_questions <- [question]      # fall back to the original question
#             filters       <- {}
#         return sub_questions, filters
MAX_SUBQUESTIONS = 4


class QueryFilters(BaseModel):
    equipment_model: str | None = Field(None, description="one of NS-200, NS-220, GL-100, or null")
    doc_type: str | None = Field(None, description="one of manual, troubleshooting, sop, or null")


class Decomposition(BaseModel):
    sub_questions: list[str] = Field(description="1 to 4 simple, self-contained questions")
    filters: QueryFilters = Field(description="metadata filters implied by the question")


_PARSER = JsonOutputParser(pydantic_object=Decomposition)

_DECOMP_PROMPT = ChatPromptTemplate.from_template(
    "You split field-engineer questions about telecom tower equipment.\n"
    "Return at most 4 sub-questions, each answerable on its own.\n"
    "If the question is already simple, return it unchanged as one sub-question.\n"
    "Set equipment_model only if the question names NS-200, NS-220 or GL-100.\n"
    "Set doc_type only if the question clearly asks for a procedure (troubleshooting) "
    "or a safety/escalation rule (sop); otherwise null.\n"
    "{format_instructions}\n\nQuestion: {question}"
).partial(format_instructions=_PARSER.get_format_instructions())


def decompose(question: str, llm=None) -> tuple[list[str], dict]:
    """Return (sub_questions, filters); never raises - bad JSON falls back to the question."""
    try:
        llm = llm or config.get_llm()
        data = (_DECOMP_PROMPT | llm | _PARSER).invoke({"question": question})
        if not isinstance(data, dict):
            raise ValueError(f"parser returned {type(data).__name__}, not a dict")
        subs = [s for s in (data.get("sub_questions") or []) if isinstance(s, str) and s.strip()]
        raw = data.get("filters") or {}
        filters = {
            "equipment_model": raw.get("equipment_model") if raw.get("equipment_model") in VALID_MODELS else None,
            "doc_type": raw.get("doc_type") if raw.get("doc_type") in VALID_DOC_TYPES else None,
        }
        filters = {k: v for k, v in filters.items() if v}
        return (subs[:MAX_SUBQUESTIONS] or [question]), filters
    except Exception:
        return [question], {}


# ------------------------------------------------------------------ basic retrieval
def basic_retrieve(question: str, k: int = config.BASIC_K) -> list[Document]:
    """Baseline: plain dense similarity search, no filters, no rerank."""
    return ingest.get_store().similarity_search(question, k=k)


# --------------------------------------------------------------- advanced retrieval
# Pseudocode:
#     function advanced_retrieve(question, filters, retrieve_k=20, final_k=4):
#         subs <- decompose(question)                      # LLM, with safe fallback
#         pool <- []
#         for each sub in subs:
#             bm25  <- BM25Retriever over documents passing `filters`
#             dense <- Chroma retriever with the same filters as a `where` clause
#             hits  <- EnsembleRetriever([bm25, dense]).invoke(sub)    # RRF fusion
#             pool  <- pool + hits
#         pool <- deduplicate(pool, by chunk_id)
#         scores <- cross_encoder(original question, each chunk in pool)
#         return top final_k of pool sorted by score
def _hybrid(query: str, filters: dict | None, k: int) -> list[Document]:
    """BM25 + Chroma fused by EnsembleRetriever (RRF), with filters applied to both."""
    pool = [d for d in _all_documents() if _matches(d.metadata, filters)]
    if not pool:
        return []
    bm25 = BM25Retriever.from_documents(list(pool))
    bm25.k = k
    dense = ingest.get_store().as_retriever(
        search_kwargs={"k": k, "filter": _chroma_where(filters)}
    )
    ensemble = EnsembleRetriever(retrievers=[bm25, dense], weights=config.RRF_WEIGHTS)
    return ensemble.invoke(query)


def rerank(question: str, docs: list[Document], final_k: int) -> list[Document]:
    """Score every candidate against the original question, keep the best final_k."""
    if not docs:
        return []
    scores = _cross_encoder().predict([(question, d.page_content) for d in docs])
    ranked = sorted(zip(docs, scores), key=lambda x: -x[1])
    out = []
    for doc, score in ranked[:final_k]:
        doc = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
        doc.metadata["rerank_score"] = round(float(score), 3)
        out.append(doc)
    return out


def advanced_retrieve(
    question: str,
    filters: dict | None = None,
    retrieve_k: int = config.RETRIEVE_K,
    final_k: int = config.FINAL_K,
    sub_questions: list[str] | None = None,
) -> tuple[list[Document], dict]:
    """Decompose -> hybrid search per sub-question -> dedupe -> rerank -> top final_k."""
    subs = sub_questions or [question]
    pool, seen = [], set()
    for sub in subs:
        for doc in _hybrid(sub, filters, retrieve_k):
            cid = doc.metadata["chunk_id"]
            if cid not in seen:
                seen.add(cid)
                pool.append(doc)
    kept = rerank(question, pool, final_k)
    trace = {
        "sub_questions": subs,
        "filters": filters or {},
        "candidates": len(pool),
        "kept": [d.metadata["chunk_id"] for d in kept],
    }
    return kept, trace
