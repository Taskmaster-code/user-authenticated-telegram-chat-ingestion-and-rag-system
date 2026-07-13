from typing import List
from llm.ollama_client import embed_text, EMBED_MODEL


def embed_chunks(chunk_texts: List[str]) -> List[List[float]]:
    """Runs at ingestion time only — independent of whichever chat model is
    selected in the dropdown, so switching models never triggers re-embedding."""
    return [embed_text(text, model=EMBED_MODEL) for text in chunk_texts]