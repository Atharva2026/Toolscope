#!/usr/bin/env bash
# Run the demo comparison (baseline catalog vs + Linear) for one real model and keep the results.
#
#   scripts/real_run.sh <provider:model> [k] [workers] [task files...]
#
# Optional env:  NAME=<results subfolder>  (default: the model slug)
#                FILTER=<regex on task ids>
#
# Re-running the same command resumes from the per-model cache (useful after a daily-quota stop).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; K="${2:-3}"; W="${3:-4}"; shift $(( $# < 3 ? $# : 3 ))
SLUG="$(echo "$MODEL" | tr ':/' '__')"
OUT="results/${NAME:-$SLUG}"; CACHE=".toolscope/cache-$SLUG.sqlite"
mkdir -p "$OUT"
ARGS=(-m "$MODEL" -k "$K" --workers "$W" --cache "$CACHE")
for t in "$@"; do ARGS+=(--tasks "$t"); done
[ -n "${FILTER:-}" ] && ARGS+=(--filter "$FILTER")
T=".venv/bin/toolscope"

$T eval "${ARGS[@]}" -o "$OUT/base.json"
$T eval -c examples/demo/toolscope.pr.yaml "${ARGS[@]}" -o "$OUT/pr.json"
$T diff "$OUT/base.json" "$OUT/pr.json" -c examples/demo/toolscope.pr.yaml --lock examples/demo/pr.lock.json \
   --json "$OUT/diff.json" --comment "$OUT/comment.md" --no-fail
echo "done: $OUT"
