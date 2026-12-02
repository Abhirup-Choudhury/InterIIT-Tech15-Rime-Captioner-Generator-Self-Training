# Sourced by every repro/ wrapper: link the user's data/model paths into place (repro/link_paths.py) and export
# RIME_C1 / RIME_C2 / RIME_G1 / RIME_G2 / RIME_MOSS_BASE / RIME_SFT_TRAIN_TX / RIME_RELEASE_DIR when they are given
# (repro/paths.env, $RIME_PATHS, or the environment). Needs REPO set.
_rime_py="$REPO/rime_grpo/.venv/bin/python"
[[ -x "$_rime_py" ]] || _rime_py=python3
"$_rime_py" "$REPO/repro/link_paths.py" --quiet
eval "$("$_rime_py" "$REPO/repro/link_paths.py" --quiet --print-models | sed 's/^/export /')"
RIME_RELEASE_DIR="${RIME_RELEASE_DIR:-$REPO/release}"
export RIME_RELEASE_DIR
