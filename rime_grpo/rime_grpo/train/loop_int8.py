"""EXPERIMENTAL: the unchanged GRPO loop (loop.py) with the Qwen backbone in LLM.int8 (moss_policy_int8.py).

loop.main() imports `load_policy` and `sync_vllm_weights` from moss_policy inside the function, so replacing those
two module attributes before calling it is enough; every other part of the step (logging, sync check, checksums,
memory sampler, checkpoints) is the pipeline's own. Started by `./train_int8` (scripts/rime_train_int8.py) with the
same arguments as `-m rime_grpo.train.loop`. Settings come from the environment (moss_policy_int8.settings()):
RIME_INT8_PUSH=dequant|cpu_bf16, RIME_INT8_THRESHOLD=6.0, RIME_INT8_FREE_INPUT=1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from . import loop
from . import moss_policy
from . import moss_policy_int8 as MQ


def _arg(name: str) -> str | None:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def main() -> None:
    moss_policy.load_policy = MQ.load_policy_int8
    moss_policy.sync_vllm_weights = MQ.sync_vllm_weights_int8
    run_dir, rank = _arg("--run-dir"), _arg("--rank")
    if run_dir and rank == "0":
        import bitsandbytes
        info = dict(MQ.settings(), bitsandbytes=bitsandbytes.__version__, quantized=f"{MQ.EXPECTED_INT8} linears "
                    f"under {MQ.LLM_LAYER_PREFIX}*", kept_bf16=MQ.SKIP_MODULES + ["embed_tokens", "norms"])
        (Path(run_dir) / "int8.json").write_text(json.dumps(info, indent=1))
    loop.main()


if __name__ == "__main__":
    main()
