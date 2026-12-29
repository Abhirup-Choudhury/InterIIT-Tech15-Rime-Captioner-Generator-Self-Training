#!/usr/bin/env bash
# Pack only what a new machine (RunPod) needs into transfer/, to be carried over a laptop and sent with scp.
#
#   scripts/make_transfer_bundle.sh                full bundle (code, data, captioner)   ~24 GB
#   scripts/make_transfer_bundle.sh --code-only    only code, into transfer/code_update/ (after code changes) ~14 MB
#
# Output: transfer/ with 2 GB pieces (a failed copy only repeats one piece; also fits FAT32 USB sticks),
# SHA256SUMS and unpack.sh. Not included on purpose: .env (the API key), .venv, runs, logs, git history.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/transfer"
CODE_ONLY=0
case "${1:-}" in
  "") ;;
  --code-only) CODE_ONLY=1 ;;
  *) echo "usage: $0 [--code-only]" >&2; exit 2 ;;
esac
cd "$ROOT"

CODE=(train train_int8 requirements.txt CLAUDE.md TRAINING_GUIDE.md .gitignore grpo_paper.pdf
      configs rime_grpo scripts bench tests sample_10k.txt sample_20k.txt qa_anchors.zip
      third_party/MOSS-Audio/src third_party/MOSS-Audio/pyproject.toml third_party/MOSS-Audio/README.md
      results/round1/zs_code results/round1/zs_data/prompts.jsonl results/round1/round1_manifest.json)
DATA=(dataset/features.sqlite dataset/pipeline.sqlite dataset/pipeline.sqlite-wal data/index data/audio)
MODEL=(models/moss_round1)

need=("${CODE[@]}")
[ "$CODE_ONLY" = 1 ] || need+=("${DATA[@]}" "${MODEL[@]}")
for p in "${need[@]}"; do [ -e "$p" ] || { echo "missing: $p" >&2; exit 1; }; done

# a code-only update goes to its own folder, so it never deletes the data and captioner pieces of a full bundle
[ "$CODE_ONLY" = 0 ] || OUT="$ROOT/transfer/code_update"
rm -rf "$OUT"
mkdir -p "$OUT"
echo "packing code ..."
tar -czf "$OUT/code.tar.gz" --exclude=__pycache__ --exclude='*.pyc' --exclude=.env "${CODE[@]}"
if [ "$CODE_ONLY" = 0 ]; then
  echo "packing data (audio + sqlite) ..."
  tar -cf - "${DATA[@]}" | split -b 2G -d - "$OUT/data.tar.part"
  echo "packing captioner ..."
  tar -cf - "${MODEL[@]}" | split -b 2G -d - "$OUT/model.tar.part"
fi

cat > "$OUT/unpack.sh" <<'EOF'
#!/usr/bin/env bash
# On the pod:  bash unpack.sh [target folder]     (default /workspace/rime_grpo)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${1:-/workspace/rime_grpo}"
cd "$HERE"
echo "checking checksums ..."
sha256sum -c SHA256SUMS
mkdir -p "$DEST"
echo "unpacking code -> $DEST"
tar -xzf code.tar.gz -C "$DEST" --no-same-owner
for name in data model; do
  if ls $name.tar.part* >/dev/null 2>&1; then
    echo "unpacking $name"
    cat $name.tar.part* | tar -xf - -C "$DEST" --no-same-owner
  fi
done
echo "done. Next: TRAINING_GUIDE.md section 7.5. The pieces in $HERE can now be deleted."
EOF
( cd "$OUT" && sha256sum code.tar.gz $(ls *.tar.part* 2>/dev/null) > SHA256SUMS )
echo
ls -lh "$OUT" | awk '{print $5, $9}'
du -sh "$OUT" | awk '{print "total", $1}'
