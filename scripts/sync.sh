#!/usr/bin/env bash
# Safe two-way sync. --update (-u): never overwrite a file that is newer on the receiving side.
# Remote (~/ig on l40) is the source of truth for lab/, generators/, runs/. Local pushes harness code.
set -e
cd "$(dirname "$0")/.."
X="--exclude .git/ --exclude .venv*/ --exclude __pycache__/ --exclude data/ --exclude runs/ --exclude third_party/sob/data/ --exclude lab/.lock"
rsync -azu $X ./ l40:~/ig/
rsync -azu --exclude .lock l40:~/ig/lab/ ./lab/
rsync -azu l40:~/ig/generators/ ./generators/
rsync -azu l40:~/ig/checkpoint.md l40:~/ig/program.md ./ 2>/dev/null || true
rsync -azu --include '*/' --include 'result.json' --include 'score.json' --include 'experiment.yaml' --include 'run.log' \
  --exclude '*' l40:~/ig/runs/ ./runs/ 2>/dev/null || true
