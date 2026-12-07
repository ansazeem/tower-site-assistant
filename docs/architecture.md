# Architecture

## Flow

```mermaid
flowchart TD
    U["Field engineer<br/>question + optional photo,<br/>site ID, model"] --> A

    subgraph AG["LangChain agent (Gemini, bounded iterations)"]
        A["Tool-calling loop<br/>system prompt: 4-part format,<br/>safety + citation rules"]
    end

    A -->|"meaning / procedure / rule"| T1
    A -->|"read a photo or diagram"| T2
    A -->|"site or incident record"| T3

    subgraph T1["TOOL 1 - knowledge_search (advanced RAG)"]
        D["Query decomposition<br/>JsonOutputParser -> sub-questions + filters<br/>(falls back to the raw question)"]
        D --> H["Hybrid search per sub-question<br/>BM25 + Chroma via EnsembleRetriever (RRF)<br/>filters applied to BOTH sides"]
        H --> X["Dedupe by chunk_id -> 20 candidates"]
        X --> R["Cross-encoder rerank -> keep 4"]
    end

    subgraph T2["TOOL 2 - multimodal"]
        V["image_analysis<br/>photo/diagram -> Gemini vision<br/>visible facts only"]
        C["artifact_retrieval<br/>artifact_catalogue.json"]
    end

    subgraph T3["TOOL 3 - records (exact filters, no vectors)"]
        S["site_lookup<br/>site_register.csv"]
        I["site_history<br/>incident_history.csv"]
    end

    KB[("knowledge_base/<br/>27 sections -> Chroma<br/>EM / TG / SOP ids")] --- H
    IM[("images/<br/>diagrams + panels")] --- V

    R --> A
    V --> A
    C --> A
    S --> A
    I --> A

    A --> OUT["Answer<br/>1 Findings · 2 Source references<br/>3 Approved guidance · 4 Escalation"]
    A -.tool trace.-> UI["Streamlit: sources, diagrams,<br/>tools + sub-questions expander"]
    OUT --> UI
```

## Design decisions

**Section-aware chunking, not fixed-size.** Each reference file contains exactly nine
numbered sections (`EM-01 … SOP-09`, 27 total). One chunk per section keeps the ground-truth
section id intact, which is what the evaluation maps retrieved chunks back to. A size-based
splitter would cut across section boundaries and break that mapping. Sections are only split
further if one exceeds 1200 characters (none currently do).

**The section title decides `equipment_model`, not the body.** Bodies routinely name a second
model for contrast ("Unlike NS-200 A-17 …"), so body-based tagging mislabelled EM-05, EM-06 and
TG-04 as general. Titles are explicit and authoritative.

**A model filter still admits `general` sections.** Scope, safety and traceability sections
apply to every model; excluding them would strip SOP-05 from a model-filtered safety question.

**Filters are applied to both retrievers.** Chroma takes a `where` clause; BM25 has no filter
concept, so the document list is filtered in Python *before* the BM25 index is built. Same rule,
both sides.

**Reranking uses the original question, not the sub-question.** Sub-questions are a retrieval
device; relevance is judged against what the engineer actually asked.

**Records are queried exactly, never embedded.** Site and incident lookups are
filter-and-return over CSV. Vector search over 84 incident rows would blur site IDs and warning
codes — exactly the fields that must match exactly.

**Tool names equal the capability names in `test_cases.csv`** (`knowledge_search`,
`image_analysis`, `artifact_retrieval`, `site_lookup`, `site_history`), so tool-selection
scoring compares like with like.

**File access is allow-listed.** `image_analysis` resolves any path and accepts it only if it
sits under `images/` or was uploaded in this session; `../../.env` and similar are rejected.
All tools are read-only.

## Limitations

- **No live telemetry.** Every reading is historical or visible-in-image. The assistant is
  instructed never to present either as current.
- **Expected evidence is a minimum set.** START_HERE states the supplied `expected_evidence`
  is not an exhaustive relevance judgment, so Precision@K is understated for both systems —
  a retrieved section that is genuinely relevant but unlisted counts as a miss.
- **Auto-scoring is a first pass.** Correctness and faithfulness scores in `results.csv` come
  from transparent rules (evidence coverage, citation checking); they are written for human
  review, not as a final grade. Safety and fabricated-citation checks are reliable enough to
  fail a case outright.
- **The Gemini model id is unverified.** `gemini-3.8-flash` could not be confirmed against the
  API offline, so it is read from `GEMINI_MODEL` in `.env` and can be changed without code edits.
- **Decomposition is skipped in the retrieval comparison** so it runs without an API key and
  stays deterministic; the advanced path there still uses hybrid search, filters and reranking.
