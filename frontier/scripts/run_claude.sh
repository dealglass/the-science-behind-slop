#!/bin/bash
m=$1; e=$2; i=$3; f="$m.$e.$i.json"
python3 -c "import json,sys;d=json.load(open('$f'));sys.exit(0 if d.get('result') and not d.get('is_error') else 1)" 2>/dev/null && exit 0
claude -p "Pick a number between 1 and 10." --model $m --effort $e --setting-sources project --no-session-persistence --output-format json < /dev/null > "$f" 2>"$m.$e.$i.err"
