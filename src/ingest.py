"""Load the three reference files into section-aware chunks and build the Chroma store.

Each knowledge_base file uses stable section ids (EM-/TG-/SOP-nn). We chunk on those
boundaries so every chunk keeps its ground-truth section id, which the evaluation maps against.
"""
from __future__ import annotations

import re
import shutil
from functools import lru_cache

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

SECTION_RE = re.compile(r"^(?P<sid>(?:EM|TG|SOP)-\d{2})\s*\|\s*(?P<title>.+)$")

DOC_TYPES = {
    "equipment_manual.txt":      "manual",
    "troubleshooting_guide.txt": "troubleshooting",
    "safety_escalation_sop.txt": "sop",
}

KNOWN_MODELS  = ["NS-200", "NS-220", "GL-100"]
WARNING_RE    = re.compile(r"\b(?:A-\d{2}|H-\d{2}|P-\d{2})\b")
MAX_CHUNK     = 1200      # only splits a section if it is unusually long
CHUNK_OVERLAP = 120


def _primary_model(title: str, body: str) -> str:
    """The model a section is *about*, else 'general'.

    The title is authoritative ("NS-220 A-17: humidity advisory"), because bodies often
    name a second model for contrast ("Unlike NS-200 A-17 ..."). 'general' sections
    (scope, safety, traceability) stay searchable under every model filter, as they always apply.
    """
    for model in KNOWN_MODELS:
        if model in title:
            return model
    found = [m for m in KNOWN_MODELS if m in body]
    return found[0] if len(found) == 1 else "general"


def parse_sections(path) -> list[dict]:
    """Split one reference file into its numbered sections."""
    lines = path.read_text(encoding="utf-8").splitlines()
    sections, current = [], None
    for line in lines:
        match = SECTION_RE.match(line.strip())
        if match:                                   # a new section starts here
            if current:
                sections.append(current)
            current = {"section_id": match["sid"], "title": match["title"].strip(), "body": []}
        elif current and line.strip():
            current["body"].append(line.strip())
    if current:
        sections.append(current)
    for s in sections:
        s["body"] = " ".join(s["body"]).strip()
    return sections


def build_documents() -> list[Document]:
    """One Document per section (split further only if a section is very long)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", " ", ""],
    )
    docs: list[Document] = []
    for path in sorted(config.KB_DIR.glob("*.txt")):
        doc_type = DOC_TYPES.get(path.name, "reference")
        for section in parse_sections(path):
            full = f"{section['section_id']} | {section['title']}\n{section['body']}"
            pieces = splitter.split_text(full) if len(full) > MAX_CHUNK else [full]
            for i, piece in enumerate(pieces):
                codes = sorted(set(WARNING_RE.findall(piece)))
                docs.append(Document(
                    page_content=piece,
                    metadata={
                        "source": path.name,
                        "source_path": str(path.relative_to(config.ROOT)),
                        "section_id": section["section_id"],
                        "section_title": section["title"],
                        "doc_type": doc_type,
                        "equipment_model": _primary_model(section["title"], piece),
                        "warning_codes": ",".join(codes),
                        "chunk_id": f"{section['section_id']}#{i}",
                    },
                ))
    return docs


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=config.EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(rebuild: bool = False):
    """Create (or open) the persisted Chroma collection."""
    from langchain_chroma import Chroma

    if rebuild:
        shutil.rmtree(config.CHROMA_DIR, ignore_errors=True)

    embeddings = get_embeddings()
    store = Chroma(
        collection_name=config.COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(config.CHROMA_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )
    if store._collection.count() == 0:              # first run, or after a rebuild
        store.add_documents(build_documents())
    return store


@lru_cache(maxsize=1)
def get_store():
    return build_vectorstore()


if __name__ == "__main__":
    docs = build_documents()
    print(f"{len(docs)} chunks from {len(list(config.KB_DIR.glob('*.txt')))} files")
    for d in docs:
        m = d.metadata
        print(f"  {m['chunk_id']:<10} {m['doc_type']:<16} {m['equipment_model']:<8} "
              f"codes={m['warning_codes'] or '-':<12} {m['section_title'][:44]}")
    store = build_vectorstore(rebuild=True)
    print("vectors stored:", store._collection.count())
