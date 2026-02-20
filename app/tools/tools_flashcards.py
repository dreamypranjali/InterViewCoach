# tools_flashcards.py
from typing import Any, Dict
from google.adk.tools.tool_context import ToolContext

def load_study_notes(topic: str, tool_context: ToolContext) -> Dict[str, Any]:
    """
    Load structured notes previously saved by the summary_agent under user:notes:{topic}.
    """
    state_key = f"user:notes:{topic}"
    notes = tool_context.state.get(state_key)

    if notes is None:
        return {
            "status": "not_found",
            "topic": topic,
            "message": f"No notes found under key '{state_key}'.",
        }

    return {
        "status": "ok",
        "topic": topic,
        "notes": notes,
    }
