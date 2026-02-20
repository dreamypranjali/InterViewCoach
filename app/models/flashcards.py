from pydantic import BaseModel
from typing import List


class FlashcardRequest(BaseModel):
    content: str
    # later: session_id: str | None = None


class FlashcardItem(BaseModel):
    question: str
    answer: str


class FlashcardResponse(BaseModel):
    flashcards: List[FlashcardItem]
