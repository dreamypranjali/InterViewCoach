# app/api/routes/flashcards.py
from fastapi import APIRouter
from app.models.flashcards import (
    FlashcardRequest,
    FlashcardResponse,
    FlashcardItem,
)
from app.runners.flashcard_runner import generate_flashcards

router = APIRouter(prefix="/flashcards", tags=["flashcards"])


@router.post("/", response_model=FlashcardResponse)
async def create_flashcards(req: FlashcardRequest) -> FlashcardResponse:
    """
    POST /flashcards
    Body: { "content": "..." }
    Returns: { "flashcards": [ { "question": "...", "answer": "..." }, ... ] }
    """
    raw_cards = await generate_flashcards(req.content)
    print(type(raw_cards))

    # Normalize into FlashcardItem list if runner returns dicts
    items = [
        FlashcardItem(question=c["question"], answer=c["answer"])
        for c in raw_cards
    ]
    return FlashcardResponse(flashcards=items)
