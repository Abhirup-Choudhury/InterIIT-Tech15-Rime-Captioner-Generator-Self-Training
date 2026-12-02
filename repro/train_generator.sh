#!/usr/bin/env bash
# Independent generator training (map-v2 = released g1, generator_g1_mapv2). Wraps generator_map_v2_code's own runners.
#
#   repro/train_generator.sh STAGE [STAGE ...]          stages run in the order given; each runner is resumable
#
#   envs      main venv (generator_map_v2_code/venv: scorer, DSP, runner) + F5 env (generator_benchmark/envs/f5:
#             Python 3.12, torch 2.11 cu128, transformers 5.24; pins in requirements_{main_venv,f5_env}.txt)
#   parser    f5_v1: mel cache -> DurNet duration predictor -> cross-attention stage -> full stage (picks s1500)
#             (bash run_f5_parser.sh; steps 1-4 of README section 2)
#   ctrl-v1   control maps v1 -> PitchNet -> stage a -> stage b (bash run_f5_ctrl.sh)          [v2 warm-starts from it]
#   ctrl-v2   control maps v2 (+ breath) -> stage b, 2,000 steps, flow + 0.2 x consistency    (bash run_f5_ctrl.sh --v2)
#             -> generator_f5_ctrl/checkpoints/ctrl_v2/b/final   (~4 h on one 32 GB card; training peaks ~17 GB)
#   release   -> release/generator_g1_mapv2 (bundle + SHA256SUMS + MODEL_CARD.json): repro/gen/build_bundle.py
#
# Provided separately (not in this repository): data/train_25k/{manifest.csv,audio/} (12.5k hi + 12.5k ta, 24 kHz;
# manifest columns clip_id, language, text, audio_path, duration_s, description) and the eval sets the runners probe
# with. Public weights (SPRING_F5, vocos, indic-parler-tts text encoder, flan-t5 tokenizer, IndicConformer, ECAPA,
# mHuBERT) are fetched by `repro/setup_envs.sh generator-models`.
# Note: the v1 intermediates (ctrl_v1/b/s1500, f5_v1/xattn, f5_v1/full/s1500/ema.pt) were deleted after v2 was built,
# so a from-scratch rebuild runs parser -> ctrl-v1 -> ctrl-v2 in that order (~7-8 h + ~4 h + ~4 h on one GPU).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GEN="$REPO/generator_map_v2_code"
GPU="${GPU:-0}"
source "$REPO/repro/lib/paths.sh"   # repro/paths.env: where the data and models were downloaded

stage_envs() {
  cd "$GEN"
  [[ -x venv/bin/python ]] || uv venv venv --python 3.12
  uv pip install --python venv/bin/python -r requirements_main_venv.txt
  venv/bin/python generator_benchmark/setup_envs.py f5
  uv pip install --python generator_benchmark/envs/f5/bin/python -r requirements_f5_env.txt
}

need_data() {
  [[ -f "$GEN/data/train_25k/manifest.csv" ]] || {
    echo "missing $GEN/data/train_25k/manifest.csv (provided separately: set RIME_GEN_TRAIN_DATA in repro/paths.env)" >&2; exit 1; }
}

stage_parser() { need_data; cd "$GEN"; CUDA_VISIBLE_DEVICES="$GPU" bash run_f5_parser.sh; }
stage_ctrl_v1() { need_data; cd "$GEN"; bash run_f5_ctrl.sh --gpu "$GPU"; }
stage_ctrl_v2() { need_data; cd "$GEN"; bash run_f5_ctrl.sh --v2 --gpu "$GPU"; }
stage_release() {
  "$REPO/rime_grpo/.venv/bin/python" "$REPO/repro/gen/build_bundle.py" \
    --src "$GEN/generator_f5_ctrl/checkpoints/ctrl_v2/b/final" --name generator_g1_mapv2 \
    --card "$REPO/repro/gen/cards/generator_g1_mapv2.json" --out-root "$RIME_RELEASE_DIR"
}

[[ $# -ge 1 ]] || { sed -n 2,24p "$0"; exit 2; }
for s in "$@"; do
  case "$s" in
    envs) stage_envs ;; parser) stage_parser ;; ctrl-v1) stage_ctrl_v1 ;; ctrl-v2) stage_ctrl_v2 ;;
    release) stage_release ;;
    *) echo "unknown stage $s" >&2; exit 2 ;;
  esac
done
