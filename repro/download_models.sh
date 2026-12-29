#!/usr/bin/env bash
# Download the released models (c2, g2) from the team's Google Drive folder and check every file against the frozen
# hashes in repro/model_hashes/. Details: repro/download_models.py.
#   repro/download_models.sh --dest DIR [--only c2] [--only g2]
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
exec "${PY:-$R/rime_grpo/.venv/bin/python}" "$R/repro/download_models.py" "$@"
