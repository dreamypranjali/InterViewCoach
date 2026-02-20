# app/services/rag_service.py

import os
import uuid
from typing import List, Dict, Any, Optional

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from dotenv import load_dotenv
load_dotenv()

# Persistent Chroma client (uses SQLite under the hood)
CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "chroma_db")

_client = chromadb.PersistentClient(
    path=CHROMA_DB_DIR,
    settings=Settings(anonymized_telemetry=False)
)

# Use OpenAI embeddings (you can swap this later if needed)
_embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
    api_key=os.environ.get("OPENAI_API_KEY", ""),
    model_name="text-embedding-3-small",
)
chroma_key = api_key=os.environ.get("CHROMA_OPENAI_API_KEY", "")
print("chroma...")
print(chroma_key)

def _get_collection(name: str = "agent_notes"):
    return _client.get_or_create_collection(
        name=name,
        embedding_function=_embedding_fn,
    )


def add_notes(
    texts: List[str],
    metadatas: Optional[List[Dict[str, Any]]] = None,
    ids: Optional[List[str]] = None,
    collection_name: str = "agent_notes",
) -> None:
    """
    Add one or more notes to the vector store.
    """
    col = _get_collection(collection_name)

    if ids is None:
        ids = [str(uuid.uuid4()) for _ in texts]

    if metadatas is None:
        metadatas = [{} for _ in texts]

    col.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
    )


def search_notes(
    query: str,
    n_results: int = 5,
    where: Optional[Dict[str, Any]] = None,
    collection_name: str = "agent_notes",
) -> List[Dict[str, Any]]:
    """
    Semantic search over notes.
    Optional 'where' filter can scope by session_id, agent_name, etc.
    """
    col = _get_collection(collection_name)

    result = col.query(
        query_texts=[query],
        n_results=n_results,
        where=where or {},
    )

    # Chroma returns lists; we flatten to a nicer structure
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0] if "distances" in result else [None] * len(docs)

    out: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        out.append(
            {
                "text": doc,
                "metadata": meta,
                "distance": dist,
            }
        )
    return out
