from fastapi import APIRouter
from app.api.routes import summary, flashcards

api_router = APIRouter()
api_router.include_router(summary.router)
api_router.include_router(flashcards.router)
