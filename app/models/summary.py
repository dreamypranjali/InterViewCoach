from pydantic import BaseModel


class SummaryRequest(BaseModel):
    content: str
    # later: session_id: str | None = None


class SummaryResponse(BaseModel):
    summary: str
