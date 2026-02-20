import os
import hashlib
from datetime import datetime
from typing import Dict, List, Optional

from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.environ["MONGODB_URI"]
DB_NAME = os.environ.get("MONGODB_DB", "rag_db")
COLLECTION_NAME = os.environ.get("MONGODB_COLLECTION", "docs")
VECTOR_INDEX = "vector_index"

EMBED_MODEL = os.environ.get(
    "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

# MongoDB
client = MongoClient(MONGODB_URI)
collection = client[DB_NAME][COLLECTION_NAME]

# Embeddings
embedder = SentenceTransformer(EMBED_MODEL)


def _hash_id(text: str, namespace: str) -> str:
    """Deterministic document ID"""
    h = hashlib.sha256()
    h.update(namespace.encode())
    h.update(text.encode())
    return h.hexdigest()


class MongoRAG:
    def __init__(self, namespace: str = "default"):
        self.namespace = namespace

    # ---------- INGEST ----------
    def add_document(
        self,
        text: str,
        metadata: Optional[Dict] = None,
    ) -> str:
        if not text.strip():
            raise ValueError("Document text is empty")

        embedding = embedder.encode(
            text, normalize_embeddings=True
        ).tolist()

        doc_id = _hash_id(text, self.namespace)

        doc = {
            "_id": doc_id,
            "namespace": self.namespace,
            "text": text,
            "metadata": metadata or {},
            "embedding": embedding,
            "updated_at": datetime.utcnow(),
        }

        collection.update_one(
            {"_id": doc_id},
            {
                "$set": doc,
                "$setOnInsert": {"created_at": datetime.utcnow()},
            },
            upsert=True,
        )

        return doc_id

    def add_documents(self, texts: List[str]) -> List[str]:
        ids = []
        for text in texts:
            ids.append(self.add_document(text))
        return ids

    # ---------- RETRIEVE ----------
    def retrieve(
        self,
        query: str,
        k: int = 5,
        min_score: Optional[float] = None,
    ) -> List[Dict]:
        if not query.strip():
            raise ValueError("Query is empty")

        query_vector = embedder.encode(
            query, normalize_embeddings=True
        ).tolist()

        pipeline = [
            {
                "$vectorSearch": {
                    "index": VECTOR_INDEX,
                    "path": "embedding",
                    "queryVector": query_vector,
                    "numCandidates": max(50, k * 10),
                    "limit": k
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "text": 1,
                    "metadata": 1,
                    "score": {"$meta": "vectorSearchScore"},
                }
            },
        ]

        results = list(collection.aggregate(pipeline))

        if min_score is not None:
            results = [r for r in results if r["score"] >= min_score]

        return results
