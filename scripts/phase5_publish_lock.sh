#!/usr/bin/env bash
# Phase 5 lock publication (run LOCALLY; plan §9.1, §15.3 H2). Remote writes only gitignored lock
# files; this script commits root phase5_lock.sha256 at H, tags H (lightweight), pushes main + tag,
# fast-forwards the remote, and verifies the lock there. Idempotent for an already-published tag.
set -euo pipefail
: "${PHASE5_REMOTE:?set PHASE5_REMOTE=user@host for the GPU box}"
REMOTE_DIR="${PHASE5_REMOTE_DIR:-~/ai-therapist}"
cd "$(git rev-parse --show-toplevel)"

remote() { ssh -o ConnectTimeout=15 "$PHASE5_REMOTE" "cd $REMOTE_DIR && export PATH=\"\$HOME/.local/bin:\$PATH\" && $1"; }

TAG=$(uv run --no-sync python -c 'from src.crisis import phase5_config as p; print(p.PHASE5_LOCK_TAG)')
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
scp -q "$PHASE5_REMOTE:$REMOTE_DIR/data/crisis/phase5/lock/phase5_lock.sha256" "$tmp"
C=$(remote "uv run --no-sync --frozen python -c 'import json;print(json.load(open(\"data/crisis/phase5/lock/phase5_lock.json\"))[\"phase5_code_commit\"])'")

if git ls-remote --exit-code --refs origin "refs/tags/$TAG" >/dev/null 2>&1; then
  git fetch -q --no-tags origin "refs/tags/$TAG"
  if [ "$(git show FETCH_HEAD:phase5_lock.sha256)" = "$(cat "$tmp")" ]; then
    echo "tag $TAG already published with this lock; verifying only"
  else
    echo "tag $TAG exists on origin with a different lock; bump PHASE5_LOCK_TAG (supersession)" >&2
    exit 1
  fi
else
  git diff --cached --quiet || { echo "refusing: index has staged changes" >&2; exit 1; }
  git merge-base --is-ancestor "$C" HEAD
  git diff --quiet "$C" HEAD -- src/crisis pyproject.toml uv.lock scripts
  cp "$tmp" phase5_lock.sha256
  git add -- phase5_lock.sha256
  git commit -m "chore(crisis): pin phase5 lock hash" -- phase5_lock.sha256
  [ "$(git diff-tree --no-commit-id --name-only -r HEAD)" = "phase5_lock.sha256" ]
  git tag "$TAG" HEAD
  git push origin HEAD:main
  git push origin "refs/tags/$TAG"
fi

remote "git pull --ff-only origin main && git fetch --tags origin && cmp phase5_lock.sha256 data/crisis/phase5/lock/phase5_lock.sha256 && uv run --no-sync --frozen python -c 'from src.crisis import phase5_config as p; p.verify_phase5_lock(); print(\"lock verified\")'"
