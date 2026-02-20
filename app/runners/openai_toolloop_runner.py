# app/runners/openai_toolloop_runner.py

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Callable, List

import litellm

from app.agents.summary_agent import summary_agent
from app.tools.tools_summary import fetch_url
from app.tools.rag_tools import rag_add_note_tool


# -----------------------------
# Helpers
# -----------------------------

def _json_dumps_safe(obj: Any) -> str:
    """OpenAI tool messages require content as a string."""
    if isinstance(obj, str):
        return obj
    try:
        return json.dumps(obj, ensure_ascii=False)
    except Exception:
        return str(obj)


def _get_agent_instruction(agent_obj: Any) -> str:
    instr = getattr(agent_obj, "instruction", "") or ""
    # Some ADK instructions are tuples or other types; normalize
    if not isinstance(instr, str):
        instr = str(instr)
    return instr


def _get_agent_model(agent_obj: Any) -> str:
    """
    Prefer an explicit env var so you can switch models without code edits.
    Fallback to agent.model if it's a plain string.
    """
    env_model = os.getenv("LLM_MODEL")
    if env_model:
        return env_model

    m = getattr(agent_obj, "model", None)
    if isinstance(m, str) and m.strip():
        return m.strip()

    # Safe default
    return "gpt-4o-mini"


# -----------------------------
# Tool schemas (OpenAI format)
# -----------------------------
# We define explicit schemas to avoid brittle introspection.
# If you add tools later, just add another schema + registry entry.

TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch a web page and return its plain text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The URL to fetch."}
                },
                "required": ["url"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rag_add_note_tool",
            "description": (
                "Add a note/chunk of text into the vector store. "
                "Stores `text` with optional `session_id` and `agent_name` metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Text to store (often JSON string)."},
                    "session_id": {"type": "string", "description": "Optional session identifier."},
                    "agent_name": {"type": "string", "description": "Optional agent name."},
                },
                "required": ["text"],
                "additionalProperties": False,
            },
        },
    },
]

TOOL_REGISTRY: Dict[str, Callable[..., Any]] = {
    "fetch_url": fetch_url,
    "rag_add_note_tool": rag_add_note_tool,
}


def _parse_tool_args(arg_str: Optional[str]) -> Dict[str, Any]:
    if not arg_str:
        return {}
    # LiteLLM/OpenAI gives function.arguments as JSON string
    try:
        return json.loads(arg_str)
    except Exception:
        # Keep raw, but still return dict
        return {"_raw": arg_str}


# -----------------------------
# Main runner (tool loop)
# -----------------------------

async def run_summary_agent(
    user_input: str,
    *,
    session_id: Optional[str] = None,
    max_steps: int = 8,
    verbose: bool = False,
) -> str:
    """
    Runs the existing ADK `summary_agent` using a strict OpenAI-compatible tool loop.

    - Supports tool calling via LiteLLM.
    - Ensures every assistant 'tool_calls' is followed by role='tool' messages
      for each tool_call_id (fixes your BadRequestError).
    - Returns final assistant text.

    Env:
      - LLM_MODEL: optional override (e.g., "gpt-4o-mini" or "openai/gpt-4o-mini")
      - OPENAI_API_KEY: required for OpenAI via LiteLLM
    """
    model = _get_agent_model(summary_agent)
    instruction = _get_agent_instruction(summary_agent)

    messages: List[Dict[str, Any]] = []

    # Use "system" for OpenAI-compatible behavior. LiteLLM maps it correctly.
    if instruction.strip():
        messages.append({"role": "system", "content": instruction})

    messages.append({"role": "user", "content": user_input})

    for step in range(max_steps):
        if verbose:
            print(f"\n--- LLM STEP {step+1}/{max_steps} ---")
            print("MODEL:", model)

        resp = await litellm.acompletion(
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            tool_choice="auto",
        )

        choice = resp.choices[0]
        msg = choice.message

        tool_calls = getattr(msg, "tool_calls", None)

        # If no tool calls -> final
        if not tool_calls:
            content = msg.content or ""
            messages.append({"role": "assistant", "content": content})
            if verbose:
                print("\n=== FINAL ASSISTANT TEXT ===\n")
                print(content)
            return content

        # Append assistant message with tool_calls (required by protocol)
        assistant_entry: Dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [],
        }

        for tc in tool_calls:
            # tc has: id, type, function.name, function.arguments
            assistant_entry["tool_calls"].append(
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )

        messages.append(assistant_entry)

        if verbose:
            print("\nASSISTANT TOOL_CALLS:")
            for tc in tool_calls:
                print("-", tc.id, tc.function.name, tc.function.arguments)

        # Execute tools and append role="tool" messages with tool_call_id
        for tc in tool_calls:
            tool_name = tc.function.name
            tool_args = _parse_tool_args(tc.function.arguments)

            # Inject metadata defaults if desired
            if tool_name == "rag_add_note_tool":
                # ensure agent_name is always present unless model provided
                tool_args.setdefault("agent_name", "summary_agent")
                # only set session_id if caller has it and model didn't provide
                if session_id:
                    tool_args.setdefault("session_id", session_id)

            tool_fn = TOOL_REGISTRY.get(tool_name)
            if not tool_fn:
                tool_out = {"status": "error", "error": f"Unknown tool: {tool_name}"}
            else:
                try:
                    tool_out = tool_fn(**tool_args)
                except Exception as e:
                    tool_out = {"status": "error", "error": repr(e), "tool": tool_name}

            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.id,               # CRITICAL: fixes your error
                "content": _json_dumps_safe(tool_out),
            }
            messages.append(tool_msg)

            if verbose:
                print("\nTOOL RESULT:", tool_name, "=>", tool_msg["content"][:500])

    # If we exit loop, agent kept calling tools; return best-effort
    return "ERROR: max_steps reached before producing a final answer."
