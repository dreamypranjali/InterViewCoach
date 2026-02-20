# app/api/routes/summary.py
from fastapi import APIRouter, HTTPException
from app.models.summary import SummaryRequest, SummaryResponse
from app.runners.summary_runner import summarize_content
from app.tools.rag_tools import rag_add_note_tool
import traceback

router = APIRouter(prefix="/summary", tags=["summary"])


@router.post("/", response_model=SummaryResponse)
async def summarize(req: SummaryRequest) -> SummaryResponse:
    """
    POST /summary
    Body: { "content": "..." }  (plain text or URL)
    Returns: { "summary": "..." }
    Large documents are summarized in chunks with a running summary in memory.
    """
    content = (req.content or "").strip()
    if not content:
        raise HTTPException(status_code=400, detail="content cannot be empty")
    summary_dict = await summarize_content(req.content)
    summary_text = summary_dict["summary"]

    try:
        rag_add_note_tool(
            text=summary_text,
            session_id=None,
            agent_name="summary_agent"
        )
    except Exception as e:
        # Don’t break UX; you still return the summary.
        # Log instead of print in real code.
        print(f"[RAG_SAVE_FAILED] {e}")
        traceback.print_exc()
    return SummaryResponse(summary=summary_text)
