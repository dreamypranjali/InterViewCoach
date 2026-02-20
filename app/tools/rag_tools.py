# app/tools/rag_tools.py

from typing import Any, Dict, Optional

from app.services.mongo_rag_service import MongoRAG

mongorag = MongoRAG()
from typing import Optional, Dict, Any

def rag_add_note_tool(
    text: str,
    session_id: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> Dict[str, Any]:
    print("The rag add note tool was called")
    import sys
    print("PYTHON EXEC:", sys.executable)

    try:
        import numpy as np
        print("NUMPY OK:", np.__version__)
    except Exception as e:
        print("NUMPY IMPORT FAILED:", repr(e))

    metadata: Dict[str, Any] = {}
    if session_id:
        metadata["session_id"] = session_id
    if agent_name:
        metadata["agent_name"] = agent_name

    mongorag.add_document(
        text=text,
        metadata=[metadata],
    )

    return {
        "status": "ok",
        "stored_text_length": len(text),
        "metadata": metadata,
    }



from typing import Dict, Any, Optional

def rag_search_notes_tool(
    query: str,
    top_k: int = 5,
    session_id: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Tool: search notes from vector store.

    Args:
      - query: str (required)
      - top_k: int (optional; default 5)
      - session_id: optional
      - agent_name: optional
    """

    where: Dict[str, Any] = {}

    if session_id:
        where["session_id"] = session_id
    if agent_name:
        where["agent_name"] = agent_name

    results = mongorag.retrieve(
        query=query,
        k=top_k
    )
    print("RAG DEBUG:", {"query": query, "top_k": top_k, "where": where or None, "num_results": len(results)})

    combined_context = "\n\n".join(
        f"[{i+1}] {r['text']}" for i, r in enumerate(results)
    )

    return {
        "status": "ok",
        "results": results,
        "combined_context": combined_context,
    }
