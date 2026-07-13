"""One physical Chroma collection per group_id — isolation is enforced structurally,
not by a metadata filter that could be forgotten in a later query call."""

import re
from typing import List, Dict

import chromadb

PERSIST_DIR = "data/vectorstore"


def _sanitize_collection_name(group_id: str) -> str:
    """Chroma collection names: 3-63 chars, alnum/underscore/hyphen only."""
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", f"group_{group_id}")
    if len(name) < 3:
        name = name.ljust(3, "_")
    return name[:63]


class VectorStore:
    def __init__(self, persist_dir: str = PERSIST_DIR):
        self.client = chromadb.PersistentClient(path=persist_dir)

    def get_collection(self, group_id: str):
        return self.client.get_or_create_collection(name=_sanitize_collection_name(group_id))

    def add_chunks(self, group_id: str, chunk_ids: List[str], chunk_texts: List[str],
                   chunk_metadatas: List[Dict], embeddings: List[List[float]]) -> None:
        self.get_collection(group_id).upsert(
            ids=chunk_ids,
            documents=chunk_texts,
            metadatas=chunk_metadatas,
            embeddings=embeddings,
        )

    def query(self, group_id: str, query_embedding: List[float], top_k: int = 5) -> Dict:
        return self.get_collection(group_id).query(
            query_embeddings=[query_embedding], n_results=top_k)

    def is_populated(self, group_id: str) -> bool:
        try:
            return self.get_collection(group_id).count() > 0
        except Exception:
            return False

    def count(self, group_id: str) -> int:
        try:
            return self.get_collection(group_id).count()
        except Exception:
            return 0