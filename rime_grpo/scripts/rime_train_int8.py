#!/usr/bin/env python
"""EXPERIMENTAL launcher: `./train` with the Qwen backbone in LLM.int8 (see rime_grpo/train/moss_policy_int8.py).

Same flags as ./train. It imports scripts/rime_train.py and only changes the module each trainer process runs
(rime_grpo.train.loop -> rime_grpo.train.loop_int8); the RIME_INT8_* environment variables pass through.
Run names get the prefix "int8_" unless --run-name is given. The pipeline files are not modified.

  RIME_INT8_PUSH=dequant|cpu_bf16 (default dequant)   RIME_INT8_THRESHOLD=6.0   RIME_INT8_FREE_INPUT=1
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import rime_train  # noqa: E402

_Popen = subprocess.Popen


class _Int8Popen(_Popen):
    def __init__(self, cmd, *args, **kwargs):
        if isinstance(cmd, list) and "rime_grpo.train.loop" in cmd:
            cmd = [("rime_grpo.train.loop_int8" if x == "rime_grpo.train.loop" else x) for x in cmd]
        super().__init__(cmd, *args, **kwargs)


rime_train.subprocess.Popen = _Int8Popen

if __name__ == "__main__":
    if "--run-name" not in sys.argv and "--resume" not in sys.argv and "--show-config" not in sys.argv:
        import time
        sys.argv += ["--run-name", time.strftime("int8_%m%d_%H%M%S")]
    rime_train.main()
