"""Added as required glue for app.py's ingestion step — not one of the four
explicitly-requested core modules, but ingestion can't run without it.
v1 simplification: a chunk's metadata (sender/timestamp) reflects the FIRST
message in its conversational window, used for citation display."""

from datetime import timedelta
from typing import List, Dict, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.schema import UnifiedMessage

WINDOW_GAP = timedelta(minutes=5)
_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)


def _group_into_windows(messages: List[UnifiedMessage]) -> List[List[UnifiedMessage]]:
    if not messages:
        return []
    messages = sorted(messages, key=lambda m: m.timestamp)
    windows, current = [], [messages[0]]
    for msg in messages[1:]:
        if msg.timestamp - current[-1].timestamp <= WINDOW_GAP:
            current.append(msg)
        else:
            windows.append(current)
            current = [msg]
    windows.append(current)
    return windows


def chunk_messages(messages: List[UnifiedMessage]) -> Tuple[List[str], List[Dict], List[str]]:
    """Returns (chunk_texts, chunk_metadatas, chunk_ids) ready for VectorStore.add_chunks()."""
    chunk_texts, chunk_metas, chunk_ids = [], [], []

    for window in _group_into_windows(messages):
        window_text = "\n".join(
            f"{m.sender_name}: {m.text_content}"
            + (f" [Image: {m.media_description}]" if m.media_description else "")
            for m in window if m.text_content or m.media_description
        )
        if not window_text.strip():
            continue

        first_msg = window[0]
        for i, piece in enumerate(_splitter.split_text(window_text)):
            chunk_texts.append(piece)
            chunk_metas.append({
                "sender_name": first_msg.sender_name,
                "timestamp": str(first_msg.timestamp),
                "group_id": first_msg.group_id,
                "message_ids": ",".join(m.message_id for m in window),
            })
            chunk_ids.append(f"{first_msg.group_id}_{first_msg.message_id}_{i}")

    return chunk_texts, chunk_metas, chunk_ids