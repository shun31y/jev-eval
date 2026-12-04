#!/usr/bin/env bash
# Decision Index Vision (public, 0.3) for a Jev-Vision checkpoint, through the official kit.
#
#   scripts/run_di_vision.sh [MODEL] [RUN_NAME]
#
# Env:
#   WORK=work                 suite build dir (≈4.4 GB built, ≈5.7 GB transient downloads)
#   DECISION_INDEX_FONT=...   Arial Bold .ttf for Mind2Web set-of-marks labels (needed for byte-identical rows)
#   CUDA_VISIBLE_DEVICES=...  GPU to use
#   LIMIT=N                   smoke test: first N rows only
set -euo pipefail

MODEL=${1:-IntelligenceLab/Jev-Vision-2B}
NAME=${2:-$(basename "$MODEL" | tr '[:upper:]' '[:lower:]')}
WORK=${WORK:-work}
OUT=runs/di-vision/$NAME

# 1) Build the public suite once (Winoground is gated: accept its terms on the Hub and `hf auth login` first).
if [[ ! -f $WORK/vision/vision-rows.jsonl ]]; then
  FONT_ARGS=()
  if [[ -n ${DECISION_INDEX_FONT:-} ]]; then
    FONT_ARGS=(--font "$DECISION_INDEX_FONT")
  else
    echo "WARN: DECISION_INDEX_FONT not set; Mind2Web marks use a fallback font and 'vision verify' will flag full_mind2web." >&2
  fi
  decision-index suite rebuild --vision --work "$WORK" "${FONT_ARGS[@]}"
fi

VERIFY=()
if ! decision-index vision verify --dir "$WORK/vision"; then
  echo "WARN: suite does not verify byte-for-byte (see above); running with --no-verify. Record this next to the scores." >&2
  VERIFY=(--no-verify)
fi

# 2) Run + score with the Jev engine (native Jev prompt, 1.6 MP cap).
decision-index vision pipeline --dir "$WORK/vision" \
  --engine jev_eval.di.engine:JevVisionEngine \
  --option model="$MODEL" --workers 1 \
  ${LIMIT:+--limit "$LIMIT"} "${VERIFY[@]}" \
  --out "$OUT"

echo "scores: $OUT/vision-scores.json"
