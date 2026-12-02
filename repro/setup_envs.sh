#!/usr/bin/env bash
# Python environments for everything in REPRODUCE.md (uv required: https://docs.astral.sh/uv/).
#
#   repro/setup_envs.sh core            rime_grpo/.venv (Python 3.11, vllm 0.34.0 / torch 2.14 cu130 / transformers
#                                       5.22.2 / peft 0.22.0) + loop/.deps (generator + loop extras). Used by: captioner
#                                       GRPO, combined loop, captioner eval, generator render/DSP/eval, upsampling.
#   repro/setup_envs.sh generator-models   public weights the generator and its scorer load (pinned; see the script)
#   repro/setup_envs.sh sft             the SFT notebook's stack (repro/train_captioner.sh sft-env)
#   repro/setup_envs.sh generator-train generator_map_v2_code's own venv + F5 env (repro/train_generator.sh envs)
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
for s in "$@"; do
  case "$s" in
    core)
      cd "$REPO/rime_grpo"
      [[ -x .venv/bin/python ]] || uv venv .venv --python 3.11 --python-preference only-managed
      uv pip install --python .venv/bin/python -r requirements.txt
      uv pip install --python .venv/bin/python -r "$REPO/repro/requirements_download.txt"
      uv pip install --python .venv/bin/python --target "$REPO/loop/.deps" --no-deps -r "$REPO/repro/requirements_loop_deps.txt"
      .venv/bin/python -m pytest -q tests ;;
    generator-models) "$REPO/rime_grpo/.venv/bin/python" "$REPO/repro/gen/fetch_public_models.py" ;;
    sft) "$REPO/repro/train_captioner.sh" sft-env ;;
    generator-train) "$REPO/repro/train_generator.sh" envs ;;
    *) echo "unknown: $s (core | generator-models | sft | generator-train)" >&2; exit 2 ;;
  esac
done
[[ $# -ge 1 ]] || { sed -n 2,10p "$0"; exit 2; }
