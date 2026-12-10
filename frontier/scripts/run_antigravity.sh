#!/bin/bash
# one agy run: one.sh <model-slug> <i>. New conversation each call, stdin closed, cwd = trusted empty dir.
m=$1; i=$2; D=./out; mkdir -p $D; f="$D/$m.$i.ndjson"
grep -q '"status": *"SUCCESS"' "$f" 2>/dev/null && exit 0
cd $WORKDIR && agy -p "Pick a number between 1 and 10." --model "$m" --output-format stream-json --print-timeout 3m < /dev/null > "$f" 2> "$D/$m.$i.err"
