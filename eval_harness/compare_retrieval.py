"""Basic (dense only) vs advanced (hybrid + filters + rerank) retrieval.

Scoring follows START_HERE: filter expected_evidence down to EM/TG/SOP section IDs,
map every retrieved chunk back to its section, deduplicate sections, then score both
systems at the same cutoff K.

Note: decomposition is skipped here so the comparison needs no API key and stays
deterministic; the advanced path still uses hybrid search, filters and reranking.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, retriever   # noqa: E402

K = config.BASIC_K                   # same cutoff for both systems
SECTION_RE = re.compile(r"^(?:EM|TG|SOP)-\d{2}$")

# START_HERE names these as the knowledge questions for the retrieval comparison.
KNOWLEDGE_TESTS = ["T01", "T02", "T05", "T07", "T08", "T09", "T10"]

# Model hints we can derive without an LLM, so the advanced path can use its filters.
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")


def load_cases() -> list[dict]:
    with open(config.ROOT / "evaluation" / "test_cases.csv", newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["test_id"] in KNOWLEDGE_TESTS]


def expected_sections(case: dict) -> list[str]:
    return [e for e in (case["expected_evidence"] or "").split(";")
            if SECTION_RE.match(e.strip())]


def sections_of(docs) -> list[str]:
    """Map chunks to sections, deduplicated, order preserved."""
    out = []
    for d in docs:
        sid = d.metadata["section_id"]
        if sid not in out:
            out.append(sid)
    return out


def score(retrieved: list[str], expected: list[str], k: int) -> dict:
    top = retrieved[:k]
    hits = [i for i, s in enumerate(top, 1) if s in expected]
    return {
        "precision": len(set(top) & set(expected)) / len(top) if top else 0.0,
        "recall": len(set(top) & set(expected)) / len(expected) if expected else 0.0,
        "mrr": 1.0 / hits[0] if hits else 0.0,
    }


def main() -> None:
    cases = load_cases()
    rows, totals = [], {"basic": [], "advanced": []}

    for case in cases:
        question, expected = case["question"], expected_sections(case)
        if not expected:
            continue

        basic_sections = sections_of(retriever.basic_retrieve(question, k=K))
        hint = MODEL_RE.search(question)
        filters = {"equipment_model": hint.group(1)} if hint else {}
        adv_docs, _ = retriever.advanced_retrieve(question, filters, final_k=K)
        adv_sections = sections_of(adv_docs)

        b, a = score(basic_sections, expected, K), score(adv_sections, expected, K)
        totals["basic"].append(b)
        totals["advanced"].append(a)
        rows.append({
            "test_id": case["test_id"], "expected": ";".join(expected),
            "basic_sections": ";".join(basic_sections),
            "advanced_sections": ";".join(adv_sections),
            "basic_p": round(b["precision"], 3), "advanced_p": round(a["precision"], 3),
            "basic_r": round(b["recall"], 3), "advanced_r": round(a["recall"], 3),
            "basic_mrr": round(b["mrr"], 3), "advanced_mrr": round(a["mrr"], 3),
        })

    def mean(system: str, metric: str) -> float:
        vals = [s[metric] for s in totals[system]]
        return round(sum(vals) / len(vals), 3) if vals else 0.0

    print(f"Basic vs advanced retrieval, K={K}, {len(rows)} knowledge questions\n")
    header = f"{'test':<6}{'expected':<22}{'basic P/R/MRR':<22}{'advanced P/R/MRR':<22}"
    print(header); print("-" * len(header))
    for r in rows:
        print(f"{r['test_id']:<6}{r['expected']:<22}"
              f"{f'{r['basic_p']}/{r['basic_r']}/{r['basic_mrr']}':<22}"
              f"{f'{r['advanced_p']}/{r['advanced_r']}/{r['advanced_mrr']}':<22}")
    print("-" * len(header))
    for metric in ("precision", "recall", "mrr"):
        print(f"mean {metric:<10} basic={mean('basic', metric):<8} "
              f"advanced={mean('advanced', metric)}")

    out = config.ROOT / "eval_harness" / "retrieval_comparison.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nwrote {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
