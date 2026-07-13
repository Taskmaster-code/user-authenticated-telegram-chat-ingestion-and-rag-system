import ollama

BASE_MODELS = {
    "llama3.2": {"context_window": 8192, "notes": "baseline"},
    "qwen2.5":  {"context_window": 32768},
    "phi3":     {"context_window": 4096},
    "gemma2":   {"context_window": 8192},
}


def available_models() -> dict:
    """Matches whatever's ACTUALLY pulled locally against known base names,
    using the real tag reported by `ollama list` (e.g. "llama3.2:latest")
    rather than a hardcoded guess."""
    try:
        pulled = ollama.list().get("models", [])
    except Exception:
        return {}

    available = {}
    for m in pulled:
        full_tag = m.get("name") or m.get("model", "")
        base_name = full_tag.split(":")[0]
        if base_name in BASE_MODELS:
            cfg = dict(BASE_MODELS[base_name])
            cfg["tag"] = full_tag  # real local tag, not a guess
            available[base_name] = cfg
    return available


def pull_command_for(base_name: str) -> str:
    return f"ollama pull {base_name}"