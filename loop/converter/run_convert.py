"""Run the benchmark converter (rime_rubric_v3_scoring_9786/code/converter/convert.py) with the loop's prompt folder.

The component is not edited: its prompt loader reads `converter.prompt.PROMPTS_DIR`, which is pointed at
loop/converter/prompts (v7s = v7 + GT-behaviour wording, see prompts/v7s/CHANGES.md) before convert.main() runs.
Use with --unfrozen (the FROZEN fingerprint names the GT converter) and one of the loop profiles (*.toml, prompt = "v7s").

    rime_grpo/.venv/bin/python loop/converter/run_convert.py --config loop/converter/qwen37_v7s.toml --unfrozen \
        --input X.jsonl --db X.sqlite --out X.claims.jsonl
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CONV = ROOT / "rime_rubric_v3_scoring_9786" / "code" / "converter"
PROMPTS = HERE / "prompts"


def setup() -> None:
    """Import the converter package with the loop's prompt folder. Safe to call more than once."""
    if str(CONV) not in sys.path:
        sys.path.insert(0, str(CONV))
    deps = ROOT / "loop" / ".deps"
    if deps.is_dir() and str(deps) not in sys.path:
        sys.path.append(str(deps))
    import converter
    import converter.prompt as P
    converter.PROMPTS_DIR = str(PROMPTS)
    P.PROMPTS_DIR = str(PROMPTS)


if __name__ == "__main__":
    setup()
    os.chdir(CONV)                     # convert.py resolves its default config / .env relative to its own folder
    import convert
    raise SystemExit(convert.main(sys.argv[1:]))
