# text_chunks.py
"""
Chunk long documents for processing within LLM context limits.
Uses paragraph boundaries when possible to avoid mid-sentence splits.
"""
from typing import List


def chunk_text(
    text: str,
    *,
    max_chunk_chars: int = 6000,
    overlap_chars: int = 200,
) -> List[str]:
    """
    Split text into chunks that fit within context, preferring paragraph breaks.

    Args:
        text: Full document text.
        max_chunk_chars: Target size per chunk (characters). Keeps under LLM context.
        overlap_chars: Overlap between consecutive chunks to preserve continuity.

    Returns:
        List of text chunks, in order.
    """
    text = (text or "").strip()
    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chunk_chars, n)
        slice_text = text[start:end]

        # If not at end of document, try to break at a paragraph or line boundary
        if end < n:
            last_para = slice_text.rfind("\n\n")
            last_newline = slice_text.rfind("\n")
            break_at = max(last_para, last_newline)
            if break_at > max_chunk_chars // 2:
                slice_text = slice_text[: break_at + 1].rstrip()
                end = start + break_at + 1
            # else keep end as-is (hard cut)

        chunks.append(slice_text)

        # Next window: step forward, with optional overlap
        start = end - overlap_chars if overlap_chars > 0 and end < n else end

    return chunks
