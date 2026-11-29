#!/usr/bin/env bash
# The 3-minute demo:
#   1. GitHub (+ filesystem, Slack, Notion) alone: issue-tool accuracy.
#   2. A "PR" adds a Linear server: per-tool diff with McNemar tests, collisions cross-checked.
#   3. The fixer rewrites regressed descriptions and verifies them on held-out tasks.
#   4. The headline chart: description similarity vs confusion / accuracy drop.
#
# Usage:  scripts/demo.sh [model]        e.g. scripts/demo.sh groq:llama-3.1-8b-instant
# With no model it uses mock:lexical — an offline simulator that shows the plumbing, not findings.
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL="${1:-mock:lexical}"
K="${K:-5}"
OUT=".toolscope/demo"
PR_CFG="examples/demo/toolscope.pr.yaml"
mkdir -p "$OUT"
ts() { toolscope "$@"; }

echo "== 1. snapshot both catalogs ======================================================"
ts snapshot
ts snapshot -c "$PR_CFG"

echo "== 2. lint + collide on the PR catalog ============================================"
ts lint --lock examples/demo/pr.lock.json --limit 8
ts collide -c "$PR_CFG" --limit 10

echo "== 3. eval: baseline vs PR ($MODEL, k=$K) ========================================="
ts eval -m "$MODEL" -k "$K" -o "$OUT/base.json"
ts eval -c "$PR_CFG" -m "$MODEL" -k "$K" -o "$OUT/pr.json"

echo "== 4. diff (the CI gate) ========================================================="
set +e
ts diff "$OUT/base.json" "$OUT/pr.json" -c "$PR_CFG" --lock examples/demo/pr.lock.json \
   --comment "$OUT/comment.md" --json "$OUT/diff.json"
GATE=$?
set -e

if [ "$GATE" -ne 0 ]; then
  echo "== 5. fix the regressions ========================================================"
  ts fix --base-run "$OUT/base.json" --new-run "$OUT/pr.json" -c "$PR_CFG" --lock examples/demo/pr.lock.json \
     -o "$OUT/overrides.yaml" --json "$OUT/fix.json"
  FIX_ARG=(--fix "$OUT/fix.json")
else
  echo "== 5. gate passed — nothing to fix ================================================"
  FIX_ARG=()
fi

echo "== 6. the finding + report ======================================================="
ts analyze --run "$OUT/pr.json" --lock examples/demo/pr.lock.json -c "$PR_CFG" --base-run "$OUT/base.json" \
   -o "$OUT/FINDING.md" --json "$OUT/analysis.json" > /dev/null
ts report --run "$OUT/pr.json" --base-run "$OUT/base.json" --lock examples/demo/pr.lock.json -c "$PR_CFG" \
   ${FIX_ARG[@]+"${FIX_ARG[@]}"} -o "$OUT/report.html"
echo
echo "PR comment:  $OUT/comment.md"
echo "Finding:     $OUT/FINDING.md"
echo "HTML report: $OUT/report.html"
