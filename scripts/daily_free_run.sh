#!/usr/bin/env bash
# One command per day to finish the real-model results on free tiers, within each provider's limits.
# Everything is cached per model, so each day picks up exactly where the previous one stopped.
# Run after the Gemini daily reset (midnight Pacific, ~13:30 IST).
#
#   scripts/daily_free_run.sh
#
#  1. gemini-3.5-flash-lite, GitHub-issue subset  (78 tasks x k=3 x 2 catalogs = 468 calls, one day)
#  2. gemini-3.5-flash-lite, full suite           (1,275 calls in all, incl. the 468; about 3 days)
#  3. groq gpt-oss-20b + gpt-oss-120b spot-check on create_issue tasks, k=1
#     (17 tasks x 2 catalogs = 34 calls per model, under the ~38/day free allowance)
#
# Each step's gate says "incomplete data" until all its calls have succeeded; that is expected
# until the last day. Results land in results/<name>/ (diff.json, comment.md, run files).
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=".toolscope/daily-$(date +%Y%m%d).log"
mkdir -p .toolscope
# One batch at a time: two would spend the same quota twice.
if ! mkdir .toolscope/daily.lock 2>/dev/null; then
  echo "another batch is running (or crashed: remove .toolscope/daily.lock)"; exit 3
fi
trap 'rmdir .toolscope/daily.lock' EXIT
run() { echo; echo "=== $* ==="; "$@" || echo "(step ended early — usually a daily quota; it will resume next time)"; }
{
  run env NAME=gemini-3.5-flash-lite_issues scripts/real_run.sh gemini:gemini-3.5-flash-lite 3 4 \
      tasks/github_issues.yaml
  run env NAME=gemini-3.5-flash-lite_full scripts/real_run.sh gemini:gemini-3.5-flash-lite 3 4
  for m in groq:openai/gpt-oss-20b groq:openai/gpt-oss-120b; do
    run env NAME="$(echo "$m" | tr ':/' '__')_create_issue" FILTER='^gh-ci-(0[1-9]|1[0-7])$' \
        scripts/real_run.sh "$m" 1 1 tasks/github_issues.yaml
  done
  echo; echo "=== status ==="
  for d in results/*/; do
    [ -f "$d/diff.json" ] && .venv/bin/python - "$d" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1] + "diff.json"))
o = d["overall"]
state = "INCOMPLETE" if d.get("incomplete_reason") else ("PASSED" if d["passed"] else "REGRESSION")
reg = [t["tool"] for t in d["tools"] if t["status"] == "regressed"]
print(f"{sys.argv[1]:55} {state:11} paired={o['n_tasks']:4} failed_calls={o.get('failed_fraction', 0):.0%} "
      f"acc {o['base_acc']:.1%} -> {o['new_acc']:.1%}" + (f"  regressed: {', '.join(reg)}" if reg else ""))
EOF
  done
} 2>&1 | tee -a "$LOG"
echo "log: $LOG"
