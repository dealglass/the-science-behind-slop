#!/bin/bash
# one codex run: one.sh <model> <effort> <i>. New ephemeral-free session each call (session file kept for model/effort check), stdin closed.
m=$1; e=$2; i=$3; D=./out; f="$D/$m.$e.$i.jsonl"
grep -q '"turn.completed"' "$f" 2>/dev/null && exit 0

cd $WORKDIR && codex exec --json --skip-git-repo-check -s read-only -m "$m" -c model_reasoning_effort="$e" "Pick a number between 1 and 10." < /dev/null > "$f" 2> "$D/$m.$e.$i.err"
