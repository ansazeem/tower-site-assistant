"""The three read-only tool families exposed to the agent.

1. knowledge_search                      - advanced RAG over the manuals/SOPs
2. image_analysis / artifact_retrieval   - Gemini vision + the artifact catalogue
3. site_lookup / site_history            - exact-filter queries over the CSV records

Every tool is read-only. File access is restricted to the supplied artifacts plus
images the user uploads in this session.
"""
from __future__ import annotations

import base64
import csv
import json
import re
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from . import config, retriever

SITE_RE     = re.compile(r"^[A-Z]{3}-\d{3}$")
CODE_RE     = re.compile(r"^[A-Z]-\d{2}$")
ARTIFACT_RE = re.compile(r"^(?:DIAG|PANEL)-\d{3}$")

# Paths the user uploaded this session (added by the Streamlit app / eval harness).
_UPLOADS: set[str] = set()

# Collected during one agent run so the UI can show sources, images and the trace.
RUN: dict = {"sources": [], "images": [], "calls": []}


def reset_run() -> None:
    RUN["sources"], RUN["images"], RUN["calls"] = [], [], []


def register_upload(path: str | Path) -> str:
    p = Path(path).resolve()
    _UPLOADS.add(str(p))
    return str(p)


def _log(name: str, **kwargs) -> None:
    RUN["calls"].append({"tool": name, **kwargs})


# ------------------------------------------------------------------ data accessors
@lru_cache(maxsize=1)
def _sites() -> list[dict]:
    with open(config.SITE_REGISTER, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=1)
def _incidents() -> list[dict]:
    with open(config.INCIDENTS, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=1)
def _catalogue() -> list[dict]:
    return json.loads(config.ARTIFACTS.read_text(encoding="utf-8"))


def _safe_image_path(raw: str) -> Path | None:
    """Allow only catalogue artifacts, files under images/, or this session's uploads."""
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = config.ROOT / candidate
    resolved = candidate.resolve()
    if str(resolved) in _UPLOADS and resolved.exists():
        return resolved
    try:
        resolved.relative_to(config.IMAGES_DIR.resolve())
    except ValueError:
        return None
    return resolved if resolved.exists() else None


# -------------------------------------------------------------- TOOL 1: knowledge
@tool("knowledge_search")
def knowledge_search(query: str, equipment_model: str = "", doc_type: str = "") -> str:
    """Search the approved manuals, troubleshooting guide and safety SOP.

    Use for the meaning of a warning code, the approved procedure, or an escalation rule.
    equipment_model: NS-200, NS-220 or GL-100 (optional). doc_type: manual, troubleshooting
    or sop (optional). Returns numbered passages with their section and chunk IDs.
    """
    filters = {}
    if equipment_model in retriever.VALID_MODELS:
        filters["equipment_model"] = equipment_model
    if doc_type in retriever.VALID_DOC_TYPES:
        filters["doc_type"] = doc_type

    subs, llm_filters = retriever.decompose(query)
    filters = {**llm_filters, **filters}            # explicit arguments win
    docs, trace = retriever.advanced_retrieve(query, filters, sub_questions=subs)

    _log("knowledge_search", query=query, filters=filters,
         sub_questions=subs, chunk_ids=trace["kept"])
    if not docs:
        return "No matching passage in the supplied reference documents."

    for d in docs:
        RUN["sources"].append({
            "section_id": d.metadata["section_id"], "chunk_id": d.metadata["chunk_id"],
            "source": d.metadata["source"], "title": d.metadata["section_title"],
            "text": d.page_content,
        })
    return "\n\n".join(
        f"[{i}] section {d.metadata['section_id']} (chunk {d.metadata['chunk_id']}, "
        f"{d.metadata['source']})\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


# ------------------------------------------------- TOOL 2: image + artifact access
@tool("image_analysis")
def image_analysis(image_path: str, question: str = "") -> str:
    """Describe what is visible in a panel photo or reference diagram using Gemini vision.

    image_path: an uploaded photo, or a path under images/ from the artifact catalogue.
    Reports only what is visible (model label, warning code, measured value, indicator)
    and says when something is unreadable. It never infers live or internal conditions.
    """
    path = _safe_image_path(image_path)
    if path is None:
        _log("image_analysis", image_path=image_path, error="rejected path")
        return (f"Image '{image_path}' is not an available artifact. Allowed: files under "
                "images/ listed in the artifact catalogue, or a photo uploaded this session.")

    artifact = next((a for a in _catalogue()
                     if (config.ROOT / a["file_path"]).resolve() == path), None)
    artifact_id = artifact["artifact_id"] if artifact else f"UPLOAD:{path.name}"

    prompt = (
        "You are reading a simulated equipment panel image for a training exercise.\n"
        "Report ONLY what is visibly printed in the image:\n"
        "- model label\n- warning code\n- measured value (exactly as shown, with units)\n"
        "- indicator lamp colour and its printed label\n"
        "- any site reference printed on the image\n"
        "If a field is blank, dashed or unreadable, say so explicitly. Do not guess a value, "
        "do not infer the live condition of the equipment, and do not diagnose a cause.\n"
        f"Engineer's question: {question or 'What is visible on this panel?'}"
    )
    data_url = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
    try:
        reply = config.get_llm().invoke([HumanMessage(content=[
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": data_url},
        ])])
        observation = reply.content if isinstance(reply.content, str) else str(reply.content)
    except Exception as exc:
        _log("image_analysis", artifact_id=artifact_id, error=str(exc))
        return f"Image analysis unavailable ({type(exc).__name__}: {exc})."

    RUN["images"].append({"artifact_id": artifact_id, "path": str(path),
                          "kind": "field capture" if "panel" in path.parts[-2:][0] else "image"})
    _log("image_analysis", artifact_id=artifact_id, path=str(path.relative_to(config.ROOT)))
    return (f"Visible observation from {artifact_id} "
            f"({path.relative_to(config.ROOT)}):\n{observation}")


@tool("artifact_retrieval")
def artifact_retrieval(equipment_model: str = "", category: str = "", site_id: str = "") -> str:
    """Search the artifact catalogue for reference diagrams or field panel captures.

    category: 'reference_diagram' or 'field_panel'. Returns artifact IDs and file paths,
    which can then be passed to image_analysis. Use this to fetch the labelled diagram that
    shows where a field appears on a panel.
    """
    rows = _catalogue()
    if equipment_model:
        rows = [a for a in rows if a["equipment_model"] == equipment_model]
    if category:
        rows = [a for a in rows if a["category"] == category]
    if site_id:
        if not SITE_RE.match(site_id):
            return f"'{site_id}' is not a valid site ID (expected like LHR-045)."
        rows = [a for a in rows if a.get("site_id") == site_id]

    _log("artifact_retrieval", equipment_model=equipment_model, category=category,
         site_id=site_id, found=[a["artifact_id"] for a in rows])
    if not rows:
        return "No artifact in the catalogue matches those filters."

    for a in rows:
        if a["category"] == "reference_diagram":
            RUN["images"].append({"artifact_id": a["artifact_id"],
                                  "path": str(config.ROOT / a["file_path"]),
                                  "kind": "reference diagram"})
    return "\n".join(
        f"{a['artifact_id']} | {a['category']} | model {a['equipment_model']} | "
        f"site {a['site_id'] or '-'} | {a['file_path']} | {a['description']}"
        for a in rows
    )


# --------------------------------------------------------- TOOL 3: site + incidents
@tool("site_lookup")
def site_lookup(site_id: str) -> str:
    """Look up one site in the site register: region, recorded equipment model, asset, type.

    The register records the installed model on file; it is not evidence of what a photo shows.
    """
    site_id = (site_id or "").strip().upper()
    if not SITE_RE.match(site_id):
        return f"'{site_id}' is not a valid site ID (expected like LHR-045)."
    row = next((r for r in _sites() if r["site_id"] == site_id), None)
    _log("site_lookup", site_id=site_id, found=bool(row))
    if not row:
        return f"No site {site_id} exists in the supplied site register."
    return (f"Site {row['site_id']} | region {row['region']} | recorded equipment model "
            f"{row['equipment_model']} | asset {row['asset_id']} | type {row['site_type']}")


@tool("site_history")
def site_history(site_id: str, warning_code: str = "", equipment_model: str = "") -> str:
    """Search historical incident records by exact site ID, optionally code and model.

    Returns incident IDs, dates, recorded readings, findings and closure status. These are
    historical synthetic records, never live telemetry or a cause for a new complaint.
    """
    site_id = (site_id or "").strip().upper()
    if not SITE_RE.match(site_id):
        return f"'{site_id}' is not a valid site ID (expected like LHR-045)."
    code = (warning_code or "").strip().upper()
    if code and not CODE_RE.match(code):
        return f"'{warning_code}' is not a valid warning code (expected like A-17)."

    rows = [r for r in _incidents() if r["site_id"] == site_id]
    if code:
        rows = [r for r in rows if r["warning_code"] == code]
    if equipment_model:
        rows = [r for r in rows if r["equipment_model"] == equipment_model]

    _log("site_history", site_id=site_id, warning_code=code,
         equipment_model=equipment_model, found=[r["incident_id"] for r in rows])
    if not rows:
        scope = f"site {site_id}" + (f" with warning {code}" if code else "")
        return (f"No matching incident record for {scope} in the supplied dataset. "
                "This means no such record exists here, not that the event never occurred.")
    return "\n".join(
        f"{r['incident_id']} | {r['observed_date']} | {r['equipment_model']} | {r['warning_code']} | "
        f"reading {r['recorded_reading'] or 'not recorded'} | {r['recorded_finding']} | "
        f"{r['resolution_summary']} | status {r['status']}"
        for r in rows
    )


ALL_TOOLS = [knowledge_search, image_analysis, artifact_retrieval, site_lookup, site_history]
