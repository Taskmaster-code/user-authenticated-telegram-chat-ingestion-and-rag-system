from typing import List, Dict, Tuple

from core.vector_store import VectorStore
from llm.ollama_client import embed_text, chat
from llm.model_registry import available_models

SYSTEM_TEMPLATE = """You may answer ONLY using the retrieved context blocks below.
For every factual claim, cite the sender and timestamp it came from.
If the context is insufficient to answer, say so explicitly — do not infer or fabricate.

Context:
{context}
"""

RESERVED_OUTPUT_TOKENS = 512


def _dynamic_top_k(context_window: int, min_k: int = 3, max_k: int = 20) -> int:
    """~1 retrieved chunk per 1000 tokens of context window, clamped to a sane
    range. Smaller-context models (Phi-3, 4k -> 4 chunks) retrieve less than
    larger-context ones (Qwen2.5, 32k -> 20 chunks, capped) — this is what
    makes the per-model context_window field in model_registry load-bearing,
    not just documentation. (An earlier token-budget version of this function
    looked more rigorous but every registered model's budget exceeded max_k
    regardless of context_window, so it silently always returned the same
    value — worth knowing if you tune these constants later.)"""
    return max(min_k, min(context_window // 1000, max_k))


def _format_context(retrieved: Dict) -> str:
    docs = retrieved.get("documents", [[]])[0]
    metas = retrieved.get("metadatas", [[]])[0]
    blocks = []
    for doc, meta in zip(docs, metas):
        sender = meta.get("sender_name", "unknown")
        ts = meta.get("timestamp", "unknown time")
        blocks.append(f"[{sender} @ {ts}]\n{doc}")
    return "\n\n".join(blocks) if blocks else "(no matching context found)"


def answer_query(vector_store: VectorStore, group_id: str, query: str,
                  model_key: str) -> Tuple[str, List[Dict]]:
    """Returns (answer_text, source_metadata_list). Retrieval is always scoped
    to a single group's physical collection — there is no cross-group query
    path in this function at all."""
    models = available_models()
    if model_key not in models:
        raise ValueError(
            f"'{model_key}' isn't currently pulled in Ollama (or Ollama isn't "
            f"running). Run `ollama pull {model_key}` and try again.")
    model_cfg = models[model_key]

    top_k = _dynamic_top_k(model_cfg["context_window"])
    query_embedding = embed_text(query)
    retrieved = vector_store.query(group_id, query_embedding, top_k=top_k)

    system_prompt = SYSTEM_TEMPLATE.format(context=_format_context(retrieved))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query},
    ]
    answer = chat(model_cfg["tag"], messages, num_predict=RESERVED_OUTPUT_TOKENS)

    sources = retrieved.get("metadatas", [[]])[0]
    return answer, sources