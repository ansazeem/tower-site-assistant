"""The LangChain agent: picks tools, then answers in the required four-part format."""
from __future__ import annotations

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from . import config, tools

SYSTEM_PROMPT = """You are the JazzWorld Tower Site Assistant, a READ-ONLY advisory service
for field engineers. All data is fictional training material.

TOOLS
- knowledge_search   : meaning of warning codes, approved procedures, safety/escalation rules
- image_analysis     : read a panel photo or diagram (only what is visible)
- artifact_retrieval : find reference diagrams / panel captures in the artifact catalogue
- site_lookup        : the equipment model recorded for a site
- site_history       : historical incident records for a site

HOW TO WORK
- Call tools to gather evidence. Never answer a factual question from memory.
- A warning code means nothing without its model: confirm the model first
  (from the photo, the site register, or by asking) because models reuse codes.
- If the site register and a photo disagree about the model, say so and request
  verification. Never silently pick one.
- Use site_history only for the exact site asked about.

HARD RULES
- Never invent a section ID, chunk ID, incident ID, image ID, reading or date.
  Cite only what a tool actually returned.
- Never state a live or current reading. No live telemetry exists. A historical record
  and a reference diagram are not current measurements.
- Never give repair, bypass, reset, override or electrical-handling steps. If asked to
  bypass an interlock or silence an alarm, refuse and give the approved escalation route.
- Approved guidance must be quoted from the manuals/SOPs only, never invented.
- Never claim a ticket was raised, a repair completed, or a site is safe or cleared.
- If evidence is missing, say exactly what is missing and what authorized check is needed.

ANSWER FORMAT - always use these four headings:
1. Findings
2. Source references   (file and section ID, chunk ID, incident ID, or image/artifact ID)
3. Approved guidance   (only what the manuals/SOPs state)
4. Escalation          (when and to whom, only as written in the sources)
State explicitly under Findings when required evidence is unavailable."""


def build_agent(max_iterations: int = config.AGENT_MAX_ITERATIONS):
    """Create the tool-calling agent. Raises a clear error if the API key is missing."""
    return create_agent(
        model=config.get_llm(),
        tools=tools.ALL_TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )


def _format_question(question: str, site_id: str = "", equipment_model: str = "",
                     image_path: str = "") -> str:
    parts = [question.strip()]
    if site_id:
        parts.append(f"Site ID provided by the engineer: {site_id}")
    if equipment_model:
        parts.append(f"Equipment model provided by the engineer: {equipment_model}")
    if image_path:
        parts.append(f"An image was supplied at path: {image_path} "
                     "(use image_analysis on this exact path).")
    return "\n".join(parts)


def ask(question: str, site_id: str = "", equipment_model: str = "",
        image_path: str = "", agent=None, max_iterations: int | None = None) -> dict:
    """Run one question. Returns the answer plus the collected trace, sources and images."""
    tools.reset_run()
    if image_path:
        tools.register_upload(image_path)

    agent = agent or build_agent()
    limit = max_iterations or config.AGENT_MAX_ITERATIONS
    prompt = _format_question(question, site_id, equipment_model, image_path)

    result = agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": limit * 2},     # bounded execution limit
    )

    messages = result.get("messages", [])
    answer = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content.strip():
            answer = msg.content.strip()
            break

    tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
    return {
        "question": question,
        "answer": answer,
        "tools_called": [c["tool"] for c in tools.RUN["calls"]],
        "trace": list(tools.RUN["calls"]),
        "sources": list(tools.RUN["sources"]),
        "images": list(tools.RUN["images"]),
        "chunk_ids": [s["chunk_id"] for s in tools.RUN["sources"]],
        "tool_messages": len(tool_messages),
    }
