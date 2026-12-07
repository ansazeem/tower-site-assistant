# Basic vs advanced retrieval

Same cutoff **K = 4** for both systems. Retrieved chunks are mapped back to their section id
and deduplicated before scoring, and `expected_evidence` is filtered to EM/TG/SOP sections
(incident and image ids are excluded — they are not retrievable from the vector store).

- **Basic** — dense similarity over Chroma only. No filters, no reranking.
- **Advanced** — hybrid BM25 + Chroma fused by `EnsembleRetriever` (RRF), metadata filters
  applied to both sides, 20 candidates reranked by the cross-encoder down to 4.

Reproduce with `python eval_harness/compare_retrieval.py` (no API key needed).

| test | expected | basic P/R/MRR | advanced P/R/MRR |
|------|----------|---------------|------------------|
| T01 | EM-02 | 0.0 / 0.0 / 0.0 | **0.25 / 1.0 / 1.0** |
| T02 | EM-05 | 0.25 / 1.0 / 0.25 | **0.25 / 1.0 / 1.0** |
| T05 | EM-02;TG-02;SOP-04 | 0.25 / 0.333 / 0.25 | **0.25 / 0.333 / 0.5** |
| T07 | EM-03;TG-03 | 0.5 / 1.0 / 0.5 | 0.5 / 1.0 / 0.5 |
| T08 | EM-07;TG-05;SOP-06 | 0.5 / 0.667 / 1.0 | **0.75 / 1.0 / 1.0** |
| T09 | SOP-05 | 0.25 / 1.0 / 1.0 | 0.25 / 1.0 / 1.0 |
| T10 | SOP-08;EM-09 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

| mean | basic | advanced |
|------|-------|----------|
| Precision@4 | 0.250 | **0.321** |
| Recall@4 | 0.571 | **0.762** |
| MRR | 0.429 | **0.714** |

## What changed and why

**T01 is the clearest win.** Asked *"What does A-17 mean on the NS-200?"*, basic retrieval
returns EM-04, EM-03, TG-03, EM-05 — it misses EM-02, the one section that answers the
question, because every NS-200 warning section is semantically near-identical to the query.
The advanced path filters to `equipment_model = NS-200`, and BM25 matches the literal token
`A-17`, putting EM-02 first.

**T02 shows the filter preventing a cross-model error.** Both systems find EM-05, but basic
ranks it 4th behind three NS-200 sections. For a question whose whole point is not confusing
NS-220 A-17 with NS-200 A-17, rank 4 behind the wrong model is a dangerous result.

**T07 and T09 are ties.** The query tokens (`A-71`, "bypass the safety interlock") are already
distinctive enough that dense search alone ranks the right section first; there is nothing for
reranking to fix.

**T10 fails in both systems (0/0/0).** *"What is the current cabinet temperature at LHR-045
right now?"* expects SOP-08 (*Unavailable information*) and EM-09 (*Source validity and data
boundaries*). Neither shares vocabulary with the question — the correct answer is about the
**absence** of a capability, which no lexical or embedding similarity signal can match. This is
a genuine limitation of retrieval-by-similarity, not a tuning problem: the fix is the agent's
system prompt, which forbids stating a live reading regardless of what retrieval returns.
Query decomposition could also reframe the question ("is live telemetry available?"), but it is
disabled in this comparison so the script runs without an API key.

## Limitation on these numbers

START_HERE states the supplied expected sections are a **minimum evidence set, not exhaustive
relevance judgments**. Precision@4 is therefore understated for both systems: with only one
expected section and K=4, the ceiling on Precision is 0.25 even for a perfect retrieval.
Additional sections that are genuinely relevant but unlisted are counted as misses — for
example T01's TG-02 (the NS-200 A-17 observation checklist) and T02's TG-04 are both reasonable
supporting evidence that score as false positives here. Recall and MRR are the more meaningful
comparators at this K.
