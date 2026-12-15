#!/usr/bin/env bash
# Linux twin of chat.bat: same defaults, same flags, POSIX paths.
set -euo pipefail
cd "$(dirname "$0")"

# Defaults: be90 checkpoint (be series, tap_gate + BOS/EOS, val 2.9474, ~46M tokens).
CKPT="${AAIE_CKPT:-data/chatdata/run/be90/be90.ckpt}"
VOCAB="${AAIE_VOCAB:-data/chatdata/run/be90/be90.ckpt.vocab}"
BIN="${AAIE_BIN:-target-cpu/release/aaie}"
DMODEL="${AAIE_DMODEL:-512}"
LAYERS="${AAIE_LAYERS:-8}"
DFF="${AAIE_DFF:-2048}"

if [ ! -x "$BIN" ]; then
  echo "ERROR: $BIN not found or not executable."
  echo "Build it first: cargo build --release --features hip --bin aaie"
  exit 1
fi
for f in "$CKPT" "$VOCAB"; do
  if [ ! -f "$f" ]; then echo "ERROR: $f not found."; exit 1; fi
done

exec "$BIN" chat --checkpoint "$CKPT" --vocab-file "$VOCAB" \
  --d-model "$DMODEL" --n-layers "$LAYERS" --d-ff "$DFF" \
  --mixer conv --device gpu --temperature 0.4 --rep-penalty 1.2 --new 120 --context 2048 "$@"
