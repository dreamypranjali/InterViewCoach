# tools_summary.py
from typing import Any, Dict
import requests
from bs4 import BeautifulSoup
from google.adk.tools.tool_context import ToolContext


def fetch_url(url: str) -> str:
    """
    Fetch a web page and return its plain text content.
    The summary agent will read and process this text.
    """
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    text = soup.get_text(separator="\n")
    # Optional safety truncate
    return text[:40_000]


def save_notes(topic: str, notes: Dict[str, Any], tool_context: ToolContext) -> Dict[str, str]:
    """
    Save structured notes for a topic into ADK state so that other agents
    (like the flashcard agent) can retrieve them later.

    The 'notes' dict is expected to be JSON-serializable and may contain:
      - concepts: list of {id, title, summary}
      - sections: list of {id, title, summary}
      - mermaid_graph: string
      - graph_explanation: string
      - anything else you find useful.

    Data is stored under key: user:notes:{topic}
    """
    state_key = f"user:notes:{topic}"
    tool_context.state[state_key] = notes

    return {
        "status": "ok",
        "topic": topic,
        "state_key": state_key,
    }

def fetch_webpage_raw(url: str) -> Dict[str, Any]:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    return {
        "status": "ok",
        "url": url,
        "html": r.text[:250_000],  # safety cap
    }
