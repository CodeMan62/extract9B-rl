# program.md — parallel autoresearch (2 agents). Human-owned; agents read, never edit.

## Goal
Maximize SOB **Overall** (leaderboard formula, `eval/sob_eval.py score`) of a Qwen3.5-4B post-train.
Target ≥ 0.80. Selection metric in the loop = `score` from `scripts/run.py` (SOB **validation** split, never test).

## Roles
- **Agent A (lead / recipe):** data mix, sampling filters/upweights, training hyperparameters. Only A runs `promote`.
- **Agent B (analyst / data):** reads failed predictions in `runs/*/eval/evaluation/text/model/eval_records.jsonl`,
  clusters error types, writes/edits generators in `generators/` (new pool sources in `data/pool/`), proposes data fixes.
- GPUs: 1 = A; 0 and 2 = B (GPU 0 starts as the teacher/data-generation GPU). Never start a job on another agent's GPU.
- Operational details: `lab/AGENT_BRIEF.md`.

## Files
- Editable by agents: `lab/exps/*.yaml` (new files only; copy from `lab/champion.yaml`), `generators/*` (B), `lab/findings.md`.
- READ-ONLY: `eval/`, `scripts/run.py`, `scripts/prepare.py`, `configs/base_axolotl.yaml`, `third_party/`, `common/prompting.py`.
  Changing how the score is computed = invalid experiment.

## Loop (never stop until the human says so)
1. `python lab/board.py champion` + `python lab/board.py list --last 30` + read `lab/findings.md`.
2. Pick ONE hypothesis not already on the board. Write `lab/exps/expNNN.yaml` = champion + one change.
3. `python lab/board.py claim --agent A|B --sig "<knob>:<direction>" --hyp "<one line>"` — if REJECT, pick another idea.
4. `python scripts/run.py --exp lab/exps/expNNN.yaml --gpu <yours>` (quick stage, ~20 min).
5. Compare to champion's quick score. Noise margin on 400 val records ≈ ±0.008.
   - delta ≤ +0.008 → `finish --status lost|inconclusive` with a one-line lesson.
   - delta > +0.008 → run `--stage confirm`; if it still beats champion → A runs `promote --expect-champion <id>`.
     If promote says STALE, re-test the change on top of the new champion first.
6. Append a one-line lesson to `lab/findings.md` (what changed, delta, why you think so).
7. Do NOT edit `checkpoint.md` (orchestrator owns it). Promotions are visible via `lab/board.py champion`.

## Rules
- One change per experiment. Simpler wins ties.
- **Never train on ANY SOB data** (challenge rule: "Any dataset... The only exception is SOB itself"). SOB is eval-only.
  Training contexts come from `data/contexts/` (HotpotQA train with all SOB ids removed) and generators. Never train on the practice set.
- A crash costs a slot: if a run crashes, fix only your exp yaml (or generator), never the harness.
- Keep each quick run ≤ 25 min wall (data ≤ ~4k examples for LoRA screening).
