#!/usr/bin/env bash
# Phase 5 single real locked_eval (run LOCALLY; plan §10.2, §15.3 H3). Runs locked-eval on the
# remote, copies its receipt, appends it (dedup by attempt_id) to tracked phase5_eval_receipts.json,
# commits only that file, and pushes. Preserves the remote exit code.
set -uo pipefail
: "${PHASE5_REMOTE:?set PHASE5_REMOTE=user@host for the GPU box}"
REMOTE_DIR="${PHASE5_REMOTE_DIR:-~/ai-therapist}"
cd "$(git rev-parse --show-toplevel)" || exit 1

git diff --cached --quiet || { echo "refusing: index has staged changes" >&2; exit 1; }
git fetch -q origin main || exit 1
git merge-base --is-ancestor origin/main HEAD || { echo "local is behind origin/main" >&2; exit 1; }
ssh -o ConnectTimeout=15 "$PHASE5_REMOTE" "cd $REMOTE_DIR && test -z \"\$(git status --porcelain -- src/crisis pyproject.toml uv.lock)\" && git pull --ff-only origin main" || exit 1

ssh -o ConnectTimeout=15 "$PHASE5_REMOTE" "cd $REMOTE_DIR && export PATH=\"\$HOME/.local/bin:\$PATH\" && git fetch -q origin main && uv run --no-sync --frozen python -m src.crisis.phase5_run --stage locked-eval"
rc=$?

tmp=$(mktemp)
if scp -q "$PHASE5_REMOTE:$REMOTE_DIR/data/crisis/phase5/locked_eval/phase5_eval_receipt.json" "$tmp"; then
  python3 - "$tmp" <<'PY'
import json, os, sys
receipt = json.load(open(sys.argv[1]))
path = "phase5_eval_receipts.json"
data = json.load(open(path))
if not any(r.get("attempt_id") == receipt.get("attempt_id") for r in data["receipts"]):
    data["receipts"].append(receipt)
tmp = path + ".tmp"
with open(tmp, "w") as fh:
    json.dump(data, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp, path)
PY
  git add -- phase5_eval_receipts.json
  if git diff --cached --quiet -- phase5_eval_receipts.json; then
    echo "receipt already recorded; nothing to commit"
  else
    git commit -q -m "chore(crisis): record phase5 eval receipt" -- phase5_eval_receipts.json
  fi
else
  echo "WARNING: could not copy remote receipt (locked_eval rc=$rc); record it manually" >&2
fi
rm -f "$tmp"

git push -q origin HEAD:main
push_rc=$?
if [ "$push_rc" -ne 0 ] && [ "$rc" -eq 0 ]; then
  echo "locked_eval COMPLETED on remote; receipt commit is LOCAL ONLY — DO NOT rerun locked_eval (guarded by labels_opened); push manually." >&2
fi
if [ "$rc" -ne 0 ]; then exit "$rc"; fi
exit "$push_rc"
