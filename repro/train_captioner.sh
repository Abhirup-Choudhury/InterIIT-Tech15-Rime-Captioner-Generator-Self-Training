#!/usr/bin/env bash
# Independent captioner training = SFT (round 1) then GRPO, ending in the released c1 (captioner_c1_sft_grpo).
#
#   repro/train_captioner.sh STAGE [STAGE ...]      stages run in the order given; each is resumable
#
#   base        download MOSS-Audio-8B-Instruct at the pinned revision -> rime_grpo/models/moss-audio-8b-instruct
#   sft-env     build repro/.venvs/sft (the notebook's pinned stack) + a local "wheels" folder for its install cell
#   sft         execute the SFT notebook unchanged (captioner_sft_round1.ipynb) on both GPUs
#               -> runs/sft/moss_lora/best/ (LoRA r32/alpha64; expect val mean 0.12771 at step 2908)
#   merge-sft   base + SFT LoRA -> rime_grpo/models/moss_round1 (rime_grpo/scripts/merge_round1.py)
#   grpo        rime_grpo GRPO run6k on moss_round1 (375 steps, 6,000 clips of sample_10k, ~10.3 h, ~$5.4 examiner)
#   merge-grpo  moss_round1 + run6k adapter_step200 -> models/moss_r1_grpo200 (loop/merge_step200.py)
#   release     -> release/captioner_c1_sft_grpo (+ c2 if the combined run exists): repro/build_captioner_release.py
#
# Inputs provided separately (not in this repository): the 22k data (repro/check_data.py) and, for `sft`, the
# notebook-07 synthetic training set `train_tx/` (truth.jsonl, targets/targets_{short,full}.jsonl, wavs/, clips.csv);
# point RIME_SFT_TRAIN_TX (repro/paths.env) at its truth.jsonl; RIME_MOSS_BASE = an already downloaded base model. Keys: HF_TOKEN (download), OPENROUTER_API_KEY in rime_grpo/.env (grpo).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
G="$REPO/rime_grpo"
PY="$G/.venv/bin/python"
source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded
MOSS_REV="d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d"
BASE_DIR="${RIME_MOSS_BASE:-$G/models/moss-audio-8b-instruct}"   # RIME_MOSS_BASE: an existing download
SFT_VENV="$REPO/repro/.venvs/sft"
SFT_WORK="${SFT_WORK:-$REPO/runs/sft}"
SFT_TRAIN_TX="${SFT_TRAIN_TX:-${RIME_SFT_TRAIN_TX:-$REPO/data_provided/train_tx/truth.jsonl}}"
NB="$REPO/captioner_sft_round1.ipynb"

stage_base() {
  [[ -f "$BASE_DIR/model.safetensors.index.json" ]] && { echo "base present: $BASE_DIR"; return; }
  "$G/.venv/bin/hf" download OpenMOSS-Team/MOSS-Audio-8B-Instruct --revision "$MOSS_REV" --local-dir "$BASE_DIR"
}

stage_sft_env() {
  # The notebook asserts transformers 4.57.1 + peft 0.17.1 (Kaggle image: torch 2.11.0+cu130, Python 3.12+), and its
  # install cell pip-installs requirements_zs.txt from a local wheel folder, offline.
  [[ -x "$SFT_VENV/bin/python" ]] || uv venv "$SFT_VENV" --python 3.12
  uv pip install --python "$SFT_VENV/bin/python" "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu130
  uv pip install --python "$SFT_VENV/bin/python" jupyter nbconvert ipykernel pip
  local W="$SFT_WORK/inputs/wheels"
  mkdir -p "$W"
  printf '%s\n' "transformers==4.57.1" "accelerate==1.15.0" "safetensors==0.8.0" "numpy==2.1.3" "pandas==2.3.3" \
    "soundfile" "librosa" > "$W/requirements_zs.txt"
  "$SFT_VENV/bin/python" -m pip download -q -d "$W" -r "$W/requirements_zs.txt" "peft==0.17.1"
  echo "sft env ready: $SFT_VENV, wheels $W"
}

stage_sft() {
  [[ -f "$SFT_TRAIN_TX" ]] || { echo "SFT_TRAIN_TX=$SFT_TRAIN_TX not found (notebook-07 train_tx, provided separately)" >&2; exit 1; }
  mkdir -p "$SFT_WORK"
  # Paths go in through the notebook's own TX_ABSOLUTE / TX_WORK; TX_TEST_CFG is merged into its cfg.json (cell 5):
  # two replicas, one per 48 GB GPU (Kaggle: one per GPU pair of 4x L4), so accum 8 x 2 = batch 16 as on Kaggle; no
  # Kaggle session deadline.
  export ZS_INPUT_ROOT="$SFT_WORK/inputs" TX_WORK="$SFT_WORK"
  export TX_ABSOLUTE="{\"train_tx\": \"$SFT_TRAIN_TX\", \"moss_weights\": \"$BASE_DIR\", \"moss_code\": \"$G/third_party/MOSS-Audio\", \"wheels\": \"$SFT_WORK/inputs/wheels\"}"
  export TX_TEST_CFG='{"replicas": [["cuda:0", "cuda:0"], ["cuda:1", "cuda:1"]], "deadline": 1e12}'
  "$SFT_VENV/bin/jupyter" nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir "$SFT_WORK" --output executed_sft.ipynb "$NB"
  echo "SFT adapter: $SFT_WORK/moss_lora/best (val in $SFT_WORK/moss_lora/best.json)"
}

stage_merge_sft() {
  local ad="${SFT_ADAPTER:-$SFT_WORK/moss_lora/best}"
  [[ -d "$ad" ]] || ad="$REPO/models/round1_lora"          # the adapter trained on Kaggle (sha256-pinned in the manifest)
  "$PY" "$G/scripts/merge_round1.py" --base "$BASE_DIR" --adapter "$ad" --out "$G/models/moss_round1"
}

stage_grpo() {
  cd "$G"
  ./train --check --hw ada2x48
  ./train --hw ada2x48 --sample 10k --limit 6000 --run-name "${GRPO_RUN:-run6k}" --set ckpt.every=25
}

stage_merge_grpo() {
  local ad="$G/runs/${GRPO_RUN:-run6k}/adapter_step200"
  [[ -d "$ad" ]] || ad="$REPO/models/grpo_run6k_step200"
  "$PY" "$REPO/loop/merge_step200.py" --base "$G/models/moss_round1" --adapter "$ad" --out "$REPO/models/moss_r1_grpo200"
}

stage_release() { "$PY" "$REPO/repro/build_captioner_release.py" --out "$RIME_RELEASE_DIR"; }

[[ $# -ge 1 ]] || { sed -n 2,22p "$0"; exit 2; }
for s in "$@"; do
  case "$s" in
    base) stage_base ;; sft-env) stage_sft_env ;; sft) stage_sft ;; merge-sft) stage_merge_sft ;;
    grpo) stage_grpo ;; merge-grpo) stage_merge_grpo ;; release) stage_release ;;
    *) echo "unknown stage $s" >&2; exit 2 ;;
  esac
done
