"""Judge settings (open-text comparison only: `other` notes, purpose/addressee/change detail).
Closed enums, numbers, ages and times never go to the judge."""
import os

JUDGE = {
    # "hf" = Qwen3-8B via transformers (local GPU, optional), "lexical" = deterministic content-word
    # overlap fallback (CI / no GPU). The backend used is stamped on every report.
    "backend": os.environ.get("BENCH_JUDGE_BACKEND", "lexical"),
    "model_path": os.environ.get("BENCH_JUDGE_MODEL", "models/qwen3-8b"),
    "dtype": "bfloat16",
    "temperature": 0.0,
    "do_sample": False,
    "enable_thinking": False,
    "max_new_tokens": 128,
    "prompt_version": "judge-v3.0",
}
# lexical fallback thresholds (share of truth content words found in candidate text)
LEXICAL = {"same": 0.75, "vaguer": 0.4}
