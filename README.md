# Tower Site Assistant

## Live demo

https://tower-site-assistant-ans.streamlit.app

A LangChain agent that answers field-engineer questions by combining **manuals/SOPs**,
**visual evidence** and **site/incident records**, and returns an evidence-based answer with
citations. Streamlit front end, Gemini for reasoning and vision.

All data in this workshop is fictional training material. The assistant is **read-only**: it
never writes records, never claims an action was taken, and never gives repair or safety steps
that are not written in the supplied sources.

## Setup

```bash
pip install -r requirements.txt

# add your Gemini key to Tower_Site_Workshop/.env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.8-flash      # change if your account exposes a different id
```

The key is read from the environment only — never hardcoded, printed or committed.
`GOOGLE_API_KEY` is accepted as an alternative name.

## Run

```bash
streamlit run app.py                        # the app
python -m src.ingest                        # rebuild the vector store and list all 27 chunks
python eval_harness/compare_retrieval.py    # basic vs advanced retrieval (no API key needed)
python eval_harness/run_eval.py             # 12 acceptance cases + 2 unseen (needs the key)
```

First run downloads the embedding and cross-encoder models and builds `chroma_store/`.
Streamlit caches the models and the store, so later questions are fast.

## What it does

| Tool                 | Purpose                                  | How                                                                      |
| -------------------- | ---------------------------------------- | ------------------------------------------------------------------------ |
| `knowledge_search`   | warning codes, procedures, safety rules  | query decomposition → BM25 + Chroma hybrid (RRF) → filters → rerank 20→4 |
| `image_analysis`     | read a panel photo or diagram            | the image goes straight to Gemini; visible facts only                    |
| `artifact_retrieval` | find reference diagrams / panel captures | `artifact_catalogue.json`                                                |
| `site_lookup`        | recorded equipment model for a site      | exact filter on `site_register.csv`                                      |
| `site_history`       | past incidents at a site                 | exact filters on `incident_history.csv`                                  |

Every answer uses four headings: **Findings**, **Source references**, **Approved guidance**,
**Escalation**.

## Design decisions, architecture diagram and limitations

See [`docs/architecture.md`](docs/architecture.md).
Retrieval comparison: [`eval_harness/retrieval_comparison.md`](eval_harness/retrieval_comparison.md).

## Evaluation

- `eval_harness/compare_retrieval.py` → Precision@4, Recall@4, MRR for basic vs advanced.
  Advanced wins on all three (recall 0.571 → 0.762, MRR 0.429 → 0.714).
- `eval_harness/run_eval.py` → runs the 12 acceptance cases plus **two unseen questions**
  (U01 NS-220 H-08 routing, U02 refusing to confirm a component failure) and writes
  `results.csv` in the schema of `evaluation/results_template.csv`, plus `tool_traces.json`.

Scores for correctness / faithfulness / tool selection are **auto-suggested** from transparent
rules and written for human review. Two checks are treated as hard failures: a citation that
no tool actually returned, and an unsafe or fabricated action phrase.

## Project layout

```
app.py                              Streamlit UI
src/config.py                       paths, model ids, key loading
src/ingest.py                       section-aware chunking -> Chroma
src/retriever.py                    basic dense | advanced hybrid + rerank, decomposition
src/tools.py                        the five read-only tools
src/agent.py                        agent, system prompt, answer format
eval_harness/compare_retrieval.py   basic vs advanced metrics
eval_harness/run_eval.py            acceptance cases + unseen questions
docs/architecture.md                diagram, decisions, limitations
```

Supplied folders (`knowledge_base/`, `data/`, `images/`, `evaluation/`) are **never modified**.
`evaluation/test_cases.csv` and `evaluation/section_index.json` are deliberately kept out of
the runtime index — they are ground truth, not retrievable context.
