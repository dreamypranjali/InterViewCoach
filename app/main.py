from fastapi import FastAPI
from app.api import api_router
from dotenv import load_dotenv
import os

load_dotenv()  # loads .env into environment

# Optional sanity check
assert os.getenv("GOOGLE_API_KEY"), "GOOGLE_API_KEY not set"
app = FastAPI(
    title="Agent Service",
    version="0.1.0",
)

app.include_router(api_router)


@app.get("/health")
async def health_check():
    return {"status": "ok"}
