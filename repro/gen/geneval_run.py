#!/usr/bin/env python3
"""generator_map_v2_code/generator_eval/cli.py with two environment fixes and nothing else changed:

  1. its pin list includes ../dune/artifacts/models/proxy_v1.npz (a naturalness proxy of an external project, not
     shipped). Only that one entry is dropped when the file is absent; every code pin is still enforced.
     (`cli.py compare` needs the file itself and stays unavailable.)
  2. The judge is LOCAL only: Qwen/Qwen2.5-Omni-7B @ ae9e1690 (generator_eval/core/local_llm.py), fetched with
     repro/gen/fetch_public_models.py --only qwen_omni_judge. No API, no key, cost 0. Any other GENEVAL_LLM_BACKEND
     is refused.

Cache in generator_eval/cache. The interpreter is rime_grpo/.venv with loop/.deps on sys.path.

    rime_grpo/.venv/bin/python repro/gen/geneval_run.py run --run-dir OUT/dsp --mode eval --profile dev \
        --jsonl items.jsonl --ckpt-hash <sha>
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "generator_map_v2_code" / "generator_eval"


def main() -> int:
    backend = os.environ.setdefault("GENEVAL_LLM_BACKEND", "local")
    if backend != "local":
        raise SystemExit(f"geneval_run: GENEVAL_LLM_BACKEND={backend!r} refused; the generator evaluation uses the local "
                         "judge only (Qwen/Qwen2.5-Omni-7B)")
    sys.path.insert(0, str(EVAL))
    deps = str(REPO / "loop" / ".deps")
    if deps not in sys.path:
        sys.path.append(deps)
    os.chdir(EVAL)
    from core import settings
    dropped = [p for p in list(settings.PINS) if p.name == "proxy_v1.npz" and not p.is_file()]
    for p in dropped:
        settings.PINS.pop(p)
        print(f"[geneval_run] pin dropped (file not shipped): {p}", file=sys.stderr)
    import cli
    cli.main(sys.argv[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
