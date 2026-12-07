"""Streamlit UI for the Tower Site Assistant. Run with:  streamlit run app.py"""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src import agent as agent_mod
from src import config, ingest, retriever, tools

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")


# ----------------------------------------------------------------- cached resources
@st.cache_resource(show_spinner="Loading embedding model and vector store...")
def _load_store():
    ingest.get_embeddings()
    return ingest.get_store()


@st.cache_resource(show_spinner="Loading cross-encoder reranker...")
def _load_reranker():
    return retriever._cross_encoder()


@st.cache_resource(show_spinner="Starting the agent...")
def _load_agent():
    return agent_mod.build_agent()


# ------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Field context")
    site_id = st.text_input("Site ID (optional)", placeholder="LHR-045").strip().upper()
    equipment_model = st.selectbox("Equipment model (optional)",
                                   ["", "NS-200", "NS-220", "GL-100"])
    uploaded = st.file_uploader("Equipment photo (optional)", type=["png", "jpg", "jpeg"])
    if uploaded:
        st.image(uploaded, caption="Uploaded field capture", use_container_width=True)

    st.divider()
    st.caption(f"Model: `{config.GEMINI_MODEL}`")
    if not config.api_key_present():
        st.error("No Gemini API key found. Add `GEMINI_API_KEY=...` to "
                 "`Tower_Site_Workshop/.env`, then restart.")
    if st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

st.title("Tower Site Assistant")
st.caption("Read-only advisory over fictional training data. "
           "Not an operational field guide. No live telemetry exists.")

if "history" not in st.session_state:
    st.session_state.history = []


def render(entry: dict) -> None:
    """Draw one answer plus its sources, diagrams and tool trace."""
    st.markdown(entry["answer"] or "_No answer returned._")

    if entry["sources"]:
        st.subheader("Retrieved sources")
        for s in entry["sources"]:
            with st.expander(f"{s['section_id']} - {s['title']}  ({s['source']}, "
                             f"chunk {s['chunk_id']})"):
                st.write(s["text"])

    if entry["images"]:
        st.subheader("Images used")
        cols = st.columns(min(len(entry["images"]), 3))
        for col, img in zip(cols, entry["images"]):
            if Path(img["path"]).exists():
                col.image(img["path"], caption=f"{img['artifact_id']} ({img['kind']})",
                          use_container_width=True)

    with st.expander("Tools called and sub-questions"):
        if not entry["trace"]:
            st.write("No tools were called.")
        for i, call in enumerate(entry["trace"], 1):
            st.markdown(f"**{i}. `{call['tool']}`**")
            if call.get("sub_questions"):
                st.markdown("Sub-questions:")
                for q in call["sub_questions"]:
                    st.markdown(f"- {q}")
            st.json({k: v for k, v in call.items() if k not in ("tool", "sub_questions")},
                    expanded=False)


for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        render(entry)

question = st.chat_input("Ask about a warning code, a photo, a procedure or site history...")

if question:
    with st.chat_message("user"):
        st.write(question)

    if not config.api_key_present():
        with st.chat_message("assistant"):
            st.error("Cannot answer: no Gemini API key configured.")
        st.stop()

    image_path = ""
    if uploaded:                                   # persist the upload so a tool can read it
        tmp = Path(tempfile.gettempdir()) / f"tower_upload_{uploaded.name}"
        tmp.write_bytes(uploaded.getvalue())
        image_path = tools.register_upload(tmp)

    _ = (_load_store(), _load_reranker())
    with st.chat_message("assistant"), st.spinner("Consulting manuals, images and records..."):
        try:
            entry = agent_mod.ask(question, site_id=site_id,
                                  equipment_model=equipment_model,
                                  image_path=image_path, agent=_load_agent())
        except Exception as exc:                   # surface the real reason, do not crash
            st.error(f"{type(exc).__name__}: {exc}")
            st.stop()
        render(entry)

    st.session_state.history.append(entry)
