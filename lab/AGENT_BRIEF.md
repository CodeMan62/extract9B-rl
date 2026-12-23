# Agent brief (operational). Read program.md first for goal + rules.

## Where things are
- Remote GPU box: `ssh l40` (key auth, already configured). Project root on remote: `~/ig`. Work ON THE REMOTE
  (edit files with `ssh l40 'cat > ~/ig/lab/exps/expNNN.yaml <<EOF ... EOF'`). Do not edit local copies.
- venvs: `~/ig/.venv-vllm` (vLLM 0.35, eval + generation), `~/ig/.venv-train` (Axolotl 0.21.1 training).
- Base model `~/models/Qwen3.5-4B`. Teacher `~/models/Qwen3.6-35B-A3B-FP8` (fits 1 L40S, ~37 GB).
- 3× L40S 46 GB. GPU map: **0 = Agent B (teacher/generation, then experiments)**, **1 = Agent A**, **2 = Agent B**.
  Check `nvidia-smi` before launching; never launch on a GPU you don't own or that is busy.

## Data (NO SOB DATA IN TRAINING — challenge rule)
- `data/contexts/hotpot.jsonl`: 67,878 HotpotQA-train passages in SOB format with seed_question/seed_answer, all SOB ids removed.
  Slices already used: [0,3000) teacher_tasks_a; [60000,67878) hotpot_seed. Use NEW disjoint slices for new generation.
- Pools in `data/pool/<src>.jsonl` (pool_record format from `common/prompting.py`): `hotpot_seed` (7,878 simple-schema QA),
  `teacher_tasks_a` (in progress on GPU0: Qwen3.6 teacher, medium/hard schemas, self-verified).
- New generators go in `generators/` and write `data/pool/<new_src>.jsonl` via `common.prompting.pool_record`
  (keeps the prompt identical to SOB's vLLM eval prompt).

## Running an experiment
1. Write `~/ig/lab/exps/expNNN.yaml` (copy `lab/champion.yaml` if it exists, else start from `lab/exps/exp001.yaml`). Keys:
   `data: {seed, total_examples, mix: {src: weight}, filters: {src: {tag: [values]}}, upweight: {tag: {value: mult}}, max_tokens}`,
   `train:` = Axolotl overrides on `configs/base_axolotl.yaml` (LoRA r64/α128, lr 2e-4, no packing, micro_batch 2, accum 4,
   seq 8192; keep sample_packing false — packing OOMs on this model), `max_train_min`, `eval: {quick_n: 400}`.
   Experiment numbers: Agent A uses exp1xx, Agent B uses exp2xx (no collisions).
2. Claim: `ssh l40 'cd ~/ig && python3 lab/board.py claim --agent A --sig "<knob>:<dir>" --hyp "..."'`.
3. Launch detached: `ssh -f l40 'cd ~/ig && setsid nohup .venv-train/bin/python scripts/run.py --exp lab/exps/expNNN.yaml --gpu G > logs/expNNN.log 2>&1 < /dev/null &'`
4. Wait: `ssh l40 'bash ~/ig/scripts/wait_run.sh expNNN'` (blocks ≤9 min; use Bash timeout 600000; repeat until it prints result.json).
   ~1500 examples ≈ 13 min train + ~5 min merge/eval.
5. Result: `score` (SOB-validation Overall on 400 records). Champion #0 = untrained base = **0.8583**. Noise ≈ ±0.008.
6. `python3 lab/board.py finish --id N --status won|lost|inconclusive|crash --score S --delta D --lesson "..."`, append a
   line to `lab/findings.md`. A promising quick win → `--stage confirm` (adds SOB-val 1000 + practice set), then Agent A
   promotes: `python3 lab/board.py promote --id N --score S --config lab/exps/expNNN.yaml --expect-champion <current id>`.
7. Error analysis: `runs/<exp>/eval/evaluation/text/model/eval_records.jsonl` (per-record metrics) and
   `runs/<exp>/eval/responses/response_model.jsonl` (raw outputs + ground truth). Base model errors: `runs/base_quick/...` and
   full-SOB `runs/base_sob/...` (text/image/audio) — use these to find what to fix, but NEVER copy SOB contexts into training.

## Time
Autoresearch window ends at the FIRST CONFIRMED WIN (beats champion #0 0.8583 by >0.008 on quick + holds on confirm), hard stop **12:45 UTC** (18:15 IST). Then the orchestrator runs full SOB and we stop.
No separate long final training.
