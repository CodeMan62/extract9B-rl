#!/usr/bin/env bash
# Block up to ~9 min waiting for runs/<name>/result.json; prints result or progress. Exit 0 = done, 1 = still running.
R=~/ig/runs/$1
for i in $(seq 1 53); do
  if [ -f $R/result.json ]; then cat $R/result.json; exit 0; fi
  sleep 10
done
echo "still running: $(grep -vE '^W1' $R/run.log 2>/dev/null | tr '\r' '\n' | grep -E '(s/it|it/s)\]|vLLM done|Wrote' | grep -v Fetching | tail -1 | cut -c1-120)"
exit 1
