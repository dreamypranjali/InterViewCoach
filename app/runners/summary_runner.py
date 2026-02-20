# runners/summary_runner.py

from datetime import datetime
from pathlib import Path

from google.adk.runners import InMemoryRunner
from app.agents.summary_agent import summary_agent
from google.adk.agents.run_config import RunConfig
from app.utils.text_chunks import chunk_text
from app.tools.tools_summary import fetch_url

# Log file for chunk + summary (for debugging); appends. Lives in project_root/logs/
_project_root = Path(__file__).resolve().parent.parent.parent
SUMMARY_CHUNK_LOG_PATH = _project_root / "logs" / "summary_chunk_log.txt"

summary_runner = InMemoryRunner(
    agent=summary_agent,
    app_name="summary_app"
)

# When document length exceeds this (chars), use chunked summarization.
# Running summary is kept in RAM in the orchestrator, not in session/db.
CHUNKED_SUMMARY_THRESHOLD = 14_000
MAX_CHUNK_CHARS = 6_000

run_config = RunConfig(support_cfc=False, max_llm_calls=50)


def _normalize_to_text(input_text: str) -> str:
    """If input looks like a URL, fetch and return plain text; else return as-is."""
    raw = (input_text or "").strip()
    if raw.startswith("http://") or raw.startswith("https://"):
        return fetch_url(raw)
    return raw


def _extract_summary_from_events(events: list) -> str:
    """Get the final assistant text from run_debug events."""
    if not events:
        return ""
    last = events[-1].model_dump()
    parts = (last.get("content") or {}).get("parts") or []
    if not parts:
        return ""
    return parts[0].get("text", "")


def _log_chunk_summary(
    log_path: Path,
    run_started_at: datetime,
    chunk_index: int,
    total_chunks: int,
    chunk_text: str,
    summary_text: str,
) -> None:
    """Append one chunk and its summary to the log file (for debugging)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        if chunk_index == 1:
            f.write(f"\n=== Run {run_started_at.isoformat()} ===\n\n")
        f.write(f"--- Chunk {chunk_index} of {total_chunks} ---\n\n")
        f.write("[CHUNK]\n")
        f.write(chunk_text)
        if chunk_text and not chunk_text.endswith("\n"):
            f.write("\n")
        f.write("\n[SUMMARY]\n")
        f.write(summary_text)
        if summary_text and not summary_text.endswith("\n"):
            f.write("\n")
        f.write("\n")


async def _run_agent_once(user_message: str) -> str:
    """Single agent run; returns the summary text from the last event."""
    events = await summary_runner.run_debug(user_message, run_config=run_config)
    return _extract_summary_from_events(events)


async def summarize_content(input_text: str):
    """
    Summarize content in one shot or via chunked processing.

    - Small documents: one agent run.
    - Large documents: document is chunked; each chunk is summarized with the
      running summary kept in RAM in this function (not in session/db). The
      agent is invoked once per chunk with "previous summary + next section".

    Arguments:
        input_text: Either a URL or plain document text.

    Returns:
        A dict with: "summary" (str).
    """
    text = _normalize_to_text(input_text)
    if not text:
        return {"summary": ""}

    run_started_at = datetime.now()

    # Small doc: single run (no chunking, no interim memory needed)
    if len(text) <= CHUNKED_SUMMARY_THRESHOLD:
        summary_text = await _run_agent_once(text)
        _log_chunk_summary(
            SUMMARY_CHUNK_LOG_PATH,
            run_started_at,
            chunk_index=1,
            total_chunks=1,
            chunk_text=text,
            summary_text=summary_text,
        )
        return {"summary": summary_text}

    # Large doc: chunk and run with running summary in RAM
    chunks = chunk_text(text, max_chunk_chars=MAX_CHUNK_CHARS)
    running_summary: str | None = None

    for i, chunk in enumerate(chunks):
        if running_summary is None:
            user_message = (
                f"This is section 1 of {len(chunks)} of a long document. "
                "Summarize this section in the required format "
                "(bullets, concepts, Mermaid graph, explanation).\n\n"
                f"{chunk}"
            )
        else:
            user_message = (
                "Below is the current combined summary of the document so far, "
                f"followed by section {i + 1} of {len(chunks)} to incorporate.\n\n"
                "Update the summary to include this new section. "
                "Output the full updated summary in the same format "
                "(bullets, concepts, Mermaid graph, explanation).\n\n"
                "--- Current summary ---\n"
                f"{running_summary}\n\n"
                "--- New section to incorporate ---\n"
                f"{chunk}"
            )
        summary_text = await _run_agent_once(user_message)
        running_summary = summary_text
        _log_chunk_summary(
            SUMMARY_CHUNK_LOG_PATH,
            run_started_at,
            chunk_index=i + 1,
            total_chunks=len(chunks),
            chunk_text=chunk,
            summary_text=summary_text,
        )

    return {"summary": running_summary or ""}
