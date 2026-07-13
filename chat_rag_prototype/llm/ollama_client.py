"""Thin wrapper over Ollama. Prompt formatting is intentionally NOT hand-rolled
here — /api/chat applies each model's own embedded chat template, so one
role-based messages=[...] payload works unmodified across Llama/Qwen/Phi/Gemma."""

from typing import List, Dict
import ollama

EMBED_MODEL = "nomic-embed-text"


def embed_text(text: str, model: str = EMBED_MODEL) -> List[float]:
    response = ollama.embeddings(model=model, prompt=text)
    return response["embedding"]


def chat(model_tag: str, messages: List[Dict[str, str]], num_predict: int = 512) -> str:
    response = ollama.chat(
        model=model_tag,
        messages=messages,
        options={"num_predict": num_predict},
    )
    return response["message"]["content"]