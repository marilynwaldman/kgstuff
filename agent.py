"""
Knowledge Graph Extraction Agent
=================================
A Google ADK-style agent that reads a text file and extracts entities and
relationships suitable for insertion into a knowledge graph (Neo4j, Neptune,
or any graph DB).

Architecture
------------
- Tools:   read_file, extract_entities, extract_relationships, build_kg_payload
- Agent:   KGExtractionAgent  (orchestrates the tools in a ReAct loop)
- Runner:  run_agent()        (CLI entry-point)

Setup
-----
    cp .env.example .env          # then fill in your ANTHROPIC_API_KEY
    uv sync
    uv run agent.py --file sample.txt
    uv run agent.py --file sample.txt --output graph.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Load .env before anything else touches os.environ
# ---------------------------------------------------------------------------
from dotenv import load_dotenv

load_dotenv()  # reads .env in the current working directory (or any parent)

# ---------------------------------------------------------------------------
# Compatibility shim — works whether google-adk is installed or not
# ---------------------------------------------------------------------------
try:
    from google.adk.agents import Agent
    from google.adk.models.lite_llm import LiteLlm
    from google.adk.tools import FunctionTool
    from google.adk.runners import Runner
    ADK_AVAILABLE = True
except ImportError:
    ADK_AVAILABLE = False

import anthropic

# ---------------------------------------------------------------------------
# 1.  TOOL DEFINITIONS
# ---------------------------------------------------------------------------


def _parse_json_response(raw: str, array_key: str) -> dict[str, Any]:
    """Robustly parse a JSON response that may be truncated mid-stream.

    Tries three strategies in order:
    1. Clean parse of the full response.
    2. Extract the outermost {...} block and parse that.
    3. Pull every complete {...} object from inside the array and reconstruct
       a valid payload — handles responses cut off before the closing bracket.
    """
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    text = re.sub(r"\s*```$", "", text)

    # Strategy 1 — clean parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2 — find outermost { ... }
    start = text.find("{")
    end   = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    # Strategy 3 — salvage complete objects from a truncated array
    # Find every {...} block that parses cleanly
    objects: list[dict] = []
    depth = 0
    obj_start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                obj_start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and obj_start is not None:
                fragment = text[obj_start : i + 1]
                try:
                    objects.append(json.loads(fragment))
                except json.JSONDecodeError:
                    pass
                obj_start = None

    # The first object is usually the wrapper {"key": [...]};
    # if it already has the array key, great — otherwise rebuild.
    if objects:
        wrapper = objects[0]
        if array_key in wrapper:
            return wrapper
        # All objects after index 0 are array items
        return {array_key: objects[1:] if len(objects) > 1 else objects}

    return {"error": f"Could not parse JSON response", "raw": raw}

def read_file(file_path: str) -> dict[str, Any]:
    """Read a plain-text file and return its contents.

    Args:
        file_path: Absolute or relative path to the text file.

    Returns:
        {"content": <str>, "char_count": <int>} on success.
        {"error": <str>} on failure.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.exists():
        return {"error": f"File not found: {path}"}
    if not path.is_file():
        return {"error": f"Not a file: {path}"}
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        return {"content": content, "char_count": len(content)}
    except OSError as exc:
        return {"error": str(exc)}


def extract_entities(text: str) -> dict[str, Any]:
    """Extract named entities from text using Claude.

    Entities are returned as a list of dicts with keys:
        id, name, type, description

    Supported entity types: PERSON, ORGANIZATION, LOCATION, EVENT,
    CONCEPT, PRODUCT, DATE, OTHER.

    Args:
        text: Raw text to analyse.

    Returns:
        {"entities": [...]} or {"error": <str>}
    """
    client = anthropic.Anthropic()

    system = (
        "You are a precise information-extraction engine. "
        "Return ONLY valid JSON — no markdown, no commentary."
    )
    prompt = f"""Extract every named entity from the text below.

Return a JSON object with a single key "entities" whose value is an array.
Each element must have:
  "id"          : a short snake_case identifier unique within this document
  "name"        : canonical display name
  "type"        : one of PERSON | ORGANIZATION | LOCATION | EVENT | CONCEPT | PRODUCT | DATE | OTHER
  "description" : one-sentence description inferred from context (or "" if unclear)

TEXT:
\"\"\"
{text[:8000]}
\"\"\"
"""
    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            system=system,
        )
        raw = message.content[0].text
        result = _parse_json_response(raw, "entities")
        if "error" in result and "entities" not in result:
            return result
        return result
    except anthropic.APIError as exc:
        return {"error": f"Anthropic API error: {exc}"}


def extract_relationships(text: str, entities: list[dict]) -> dict[str, Any]:
    """Extract relationships between previously identified entities.

    Each relationship has:
        source_id, target_id, relation, description, confidence (0-1)

    Args:
        text:     Raw text.
        entities: Output of extract_entities (the list, not the wrapper dict).

    Returns:
        {"relationships": [...]} or {"error": <str>}
    """
    client = anthropic.Anthropic()

    entity_summary = json.dumps(
        [{"id": e["id"], "name": e["name"], "type": e["type"]} for e in entities],
        indent=2,
    )

    system = (
        "You are a precise information-extraction engine. "
        "Return ONLY valid JSON — no markdown, no commentary."
    )
    prompt = f"""Given the entities listed below and the source text, extract every meaningful
relationship between any two entities.

ENTITIES:
{entity_summary}

Return a JSON object with key "relationships", an array where each element has:
  "source_id"   : id of the subject entity
  "target_id"   : id of the object entity
  "relation"    : a concise UPPER_SNAKE_CASE predicate (e.g. WORKS_FOR, LOCATED_IN, FOUNDED_BY)
  "description" : one sentence describing the relationship
  "confidence"  : float 0.0-1.0 reflecting how explicitly stated the relationship is

TEXT:
\"\"\"
{text[:8000]}
\"\"\"
"""
    try:
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            system=system,
        )
        raw = message.content[0].text
        result = _parse_json_response(raw, "relationships")
        if "error" in result and "relationships" not in result:
            return result
        return result
    except anthropic.APIError as exc:
        return {"error": f"Anthropic API error: {exc}"}


def build_kg_payload(
    entities: list[dict],
    relationships: list[dict],
    source_file: str = "",
) -> dict[str, Any]:
    """Assemble a knowledge-graph payload ready for ingestion.

    The output format is compatible with Neo4j Bolt ingestion helpers
    and can be adapted for AWS Neptune (openCypher / Gremlin) or
    any property-graph database.

    Returns:
        {
          "metadata": {...},
          "nodes":    [...],   # graph nodes
          "edges":    [...],   # graph edges
          "cypher":   <str>,   # generated Cypher MERGE statements
        }
    """
    # ---- Nodes ----
    nodes = []
    for e in entities:
        nodes.append({
            "id": e.get("id", ""),
            "label": e.get("type", "Entity"),
            "properties": {
                "name": e.get("name", ""),
                "description": e.get("description", ""),
                "source": source_file,
            },
        })

    # ---- Edges ----
    edges = []
    for r in relationships:
        edges.append({
            "source": r.get("source_id", ""),
            "target": r.get("target_id", ""),
            "type": r.get("relation", "RELATED_TO"),
            "properties": {
                "description": r.get("description", ""),
                "confidence": r.get("confidence", 1.0),
                "source": source_file,
            },
        })

    # ---- Cypher ----
    cypher_lines = ["// Auto-generated Cypher — paste into Neo4j Browser or use with neo4j-driver\n"]
    for n in nodes:
        props = ", ".join(f'{k}: {json.dumps(v)}' for k, v in n["properties"].items())
        cypher_lines.append(
            f'MERGE (n:{n["label"]} {{id: {json.dumps(n["id"])}}}) '
            f'SET n += {{{props}}};'
        )
    cypher_lines.append("")
    for e in edges:
        props = ", ".join(f'{k}: {json.dumps(v)}' for k, v in e["properties"].items())
        cypher_lines.append(
            f'MATCH (a {{id: {json.dumps(e["source"])}}}), (b {{id: {json.dumps(e["target"])}}})\n'
            f'MERGE (a)-[r:{e["type"]}]->(b) SET r += {{{props}}};'
        )

    return {
        "metadata": {
            "source_file": source_file,
            "node_count": len(nodes),
            "edge_count": len(edges),
        },
        "nodes": nodes,
        "edges": edges,
        "cypher": "\n".join(cypher_lines),
    }


# ---------------------------------------------------------------------------
# 2.  AGENT  (native ADK when available, otherwise a ReAct loop via Anthropic)
# ---------------------------------------------------------------------------

TOOLS = [read_file, extract_entities, extract_relationships, build_kg_payload]

TOOL_DISPATCH: dict[str, Any] = {fn.__name__: fn for fn in TOOLS}

SYSTEM_PROMPT = """You are a Knowledge Graph Extraction Agent.

Your job:
1. Read the text file specified by the user.
2. Extract all named entities (people, organisations, locations, events, concepts, etc.).
3. Extract all relationships between those entities.
4. Build a structured knowledge-graph payload from the results.
5. Return the final payload to the user as pretty-printed JSON.

Follow this exact order and call the tools one at a time:
  read_file → extract_entities → extract_relationships → build_kg_payload

Always pass the full entity list (not just ids) to extract_relationships.
Always pass the source file path to build_kg_payload.
After build_kg_payload succeeds, print the JSON result and stop.
"""


class KGExtractionAgent:
    """Knowledge Graph Extraction Agent.

    Uses Google ADK when available; falls back to a hand-rolled
    tool-calling loop using the Anthropic SDK directly.
    """

    def __init__(self, file_path: str):
        self.file_path = file_path
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
        self._result: dict | None = None

    # ------------------------------------------------------------------
    # ADK path
    # ------------------------------------------------------------------
    def _run_with_adk(self) -> dict:
        from google.adk.sessions import InMemorySessionService
        from google.genai.types import Content, Part
        import asyncio
        import functools

        # ADK's FunctionTool inspects the function signature to build the tool
        # schema. A generic **kwargs wrapper has no inspectable parameters, which
        # is why the model sees build_kg_payload as taking no arguments and then
        # fails with "missing 2 required positional arguments".
        #
        # Fix: use functools.wraps to copy the original signature onto the
        # wrapper so FunctionTool generates the correct schema, then capture the
        # result as a side-effect when the tool actually runs.
        captured_payload: dict = {}

        @functools.wraps(build_kg_payload)
        def _capturing_build(
            entities: list,
            relationships: list,
            source_file: str = "",
        ) -> dict:
            nonlocal captured_payload
            result = build_kg_payload(
                entities=entities,
                relationships=relationships,
                source_file=source_file,
            )
            if "nodes" in result:
                captured_payload = result
            return result

        tools = [FunctionTool(fn) for fn in TOOLS[:-1]] + [FunctionTool(_capturing_build)]
        agent = Agent(
            name="kg_extraction_agent",
            # Non-Gemini models must be wrapped in LiteLlm — passing a plain
            # "anthropic/..." string raises ValueError from ADK's model registry.
            # LiteLlm routes the call via the LiteLLM library using ANTHROPIC_API_KEY.
            model=LiteLlm(model="anthropic/claude-sonnet-4-20250514"),
            description="Extracts entities and relationships from text for a knowledge graph.",
            instruction=SYSTEM_PROMPT,
            tools=tools,
        )
        session_svc = InMemorySessionService()
        runner = Runner(agent=agent, app_name="kg_agent", session_service=session_svc)

        async def _run():
            session = await session_svc.create_session(app_name="kg_agent", user_id="user")
            user_msg = Content(role="user", parts=[Part(text=f"Process file: {self.file_path}")])
            async for event in runner.run_async(
                user_id="user", session_id=session.id, new_message=user_msg
            ):
                pass  # drain the event stream; payload captured as side-effect

        asyncio.run(_run())
        return captured_payload

    # ------------------------------------------------------------------
    # Fallback: manual ReAct loop via Anthropic tool_use
    # ------------------------------------------------------------------
    def _build_tool_schemas(self) -> list[dict]:
        import inspect

        schemas = []
        for fn in TOOLS:
            sig = inspect.signature(fn)
            doc = inspect.getdoc(fn) or ""
            arg_docs: dict[str, str] = {}
            in_args = False
            for line in doc.splitlines():
                if line.strip().startswith("Args:"):
                    in_args = True
                    continue
                if line.strip().startswith("Returns:"):
                    in_args = False
                if in_args and ":" in line:
                    parts = line.strip().split(":", 1)
                    arg_docs[parts[0].strip()] = parts[1].strip()

            props: dict[str, Any] = {}
            required = []
            for name, param in sig.parameters.items():
                ptype = "string"
                ann = param.annotation
                if ann != inspect.Parameter.empty:
                    if ann is list or (hasattr(ann, "__origin__") and ann.__origin__ is list):
                        ptype = "array"
                props[name] = {
                    "type": ptype,
                    "description": arg_docs.get(name, ""),
                }
                if param.default is inspect.Parameter.empty:
                    required.append(name)

            schemas.append({
                "name": fn.__name__,
                "description": doc.split("\n")[0],
                "input_schema": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
            })
        return schemas

    def _run_fallback(self) -> dict:
        tools = self._build_tool_schemas()
        messages: list[dict] = [
            {"role": "user", "content": f"Process file: {self.file_path}"}
        ]

        # Capture the final payload directly when build_kg_payload runs.
        # Never rely on the agent re-emitting it as text at end_turn — that
        # step is fragile and is why graph.json came back empty.
        captured_payload: dict = {}

        print("🤖  Agent started (fallback ReAct loop)\n")

        for _ in range(20):  # safety limit
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                # Return whatever we captured — don't try to parse the prose summary.
                return captured_payload

            if response.stop_reason != "tool_use":
                break

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                tool_name = block.name
                tool_input = block.input
                print(f"  🔧  Calling tool: {tool_name}")

                fn = TOOL_DISPATCH.get(tool_name)
                if fn is None:
                    result = {"error": f"Unknown tool: {tool_name}"}
                else:
                    try:
                        # Claude passes tool arguments as JSON-serialised strings when
                        # the value originated from a previous tool_result content field.
                        # Deserialise any string values that look like JSON arrays/objects
                        # so the Python functions receive proper list/dict arguments.
                        parsed_input = {}
                        for k, v in tool_input.items():
                            if isinstance(v, str):
                                stripped = v.strip()
                                if stripped.startswith(("[", "{")):
                                    try:
                                        v = json.loads(stripped)
                                    except json.JSONDecodeError:
                                        pass
                            parsed_input[k] = v
                        result = fn(**parsed_input)
                    except Exception as exc:  # noqa: BLE001
                        result = {"error": str(exc)}

                if "error" not in result:
                    print(f"         ✓ returned keys: {list(result.keys())}")
                    # Capture the payload as soon as build_kg_payload succeeds.
                    if tool_name == "build_kg_payload" and "nodes" in result:
                        captured_payload = result
                else:
                    print(f"         ✗ error: {result['error']}")

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(result),
                })

            messages.append({"role": "user", "content": tool_results})

        return captured_payload

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------
    def run(self) -> dict:
        if ADK_AVAILABLE:
            print("Using Google ADK runner …")
            return self._run_with_adk()
        return self._run_fallback()


# ---------------------------------------------------------------------------
# 3.  CLI RUNNER
# ---------------------------------------------------------------------------

def run_agent(file_path: str, output_path: str | None = None) -> dict:
    """Run the KG extraction agent on *file_path*.

    Args:
        file_path:   Path to the input text file.
        output_path: Optional path to write the JSON result.

    Returns:
        The knowledge-graph payload dict.
    """
    agent = KGExtractionAgent(file_path=file_path)
    payload = agent.run()

    if output_path:
        Path(output_path).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\n✅  Result saved to: {output_path}")
    else:
        print("\n── KNOWLEDGE GRAPH PAYLOAD ──────────────────────────────────────")
        print(json.dumps(payload, indent=2, ensure_ascii=False))

    return payload


def main():
    parser = argparse.ArgumentParser(
        description="ADK agent: extract entities & relationships from a text file."
    )
    parser.add_argument("--file", required=True, help="Path to the input .txt file")
    parser.add_argument("--output", default=None, help="Write JSON result to this file")
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "Error: ANTHROPIC_API_KEY is not set.\n"
            "Add it to your .env file or export it in your shell."
        )

    run_agent(args.file, args.output)


if __name__ == "__main__":
    main()
