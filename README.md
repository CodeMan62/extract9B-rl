# extract-rl

Code for post-training a 9B model to extract structured JSON from long, messy documents: email threads, OCR'd invoices and bank statements, and call and meeting transcripts.

This is a personal learning project, built around the [System-1 Extraction Challenge (BLR 2026)](https://interfaze.ai/challenges/system-1-extraction-challenge-blr-2026). It is not affiliated with Interfaze.

The trained model and its model card are at [CodeMan62/interfaze-extract-9b](https://huggingface.co/CodeMan62/interfaze-extract-9b).

## Results

The final model is Qwen3.5-9B with a LoRA fine-tune (exp391) and a chat template that adds computed reference figures.

| Evaluation | Result |
|---|---|
| Official hidden set, Overall | 83.84% |
| Official hidden set, Score (90% Overall, 10% speed) | 81.49 |
| Practice set, Overall (130 documents) | 0.902 |
| Our dev set, Overall (650 generated documents) | 0.874 |
| Full public SOB, Overall (5,324 records) | 0.855 |

The official numbers come from the organisers' evaluation. The rest are our own runs with SOB's evaluation code. The template's parsers were developed on the practice documents, so that score is optimistic.

## What is here

| Path | Contents |
|---|---|
| `generators/` | Document generators with computed labels (`docs_*.py`) and teacher-labelled tasks (`gen_*.py`) |
| `common/` | Shared prompt format and document helpers |
| `scripts/` | Experiment runner, LoRA merge, weight averaging, DPO and GRPO, model packaging |
| `modal_app/` | The 9B training, evaluation and latency jobs on Modal |
| `eval/` | SOB scoring wrapper, latency test, check of the template's figures |
| `templates/` | The chat template and its parsers for statements, invoices and order emails |
| `lab/` | The agent experiment loop: board, findings and one config per experiment |
| `program.md` | The rules the agents worked under |
| `release/README.md` | The model card |

## Setup

The scripts were written for a Linux GPU machine, with this repo at `~/ig` and models in `~/models`.

```bash
git clone https://github.com/InterfazeAI/sob third_party/sob
git -C third_party/sob checkout 276353b15b2a8641cfd3829beb758897b7c2489f

bash setup_vllm.sh        # inference environment
bash setup_train.sh       # Axolotl training environment
bash setup_downloads.sh   # base model, teacher and evaluation data
```

Datasets, model weights and run outputs are not in this repo. Some configs in `lab/exps/` contain absolute paths from the original machine, so change those before running them.

One experiment, from training to score:

```bash
.venv-train/bin/python scripts/run.py --exp lab/exps/exp101.yaml --gpu 0
```

The 9B run used 8× H100 on Modal; see the header of `modal_app/train9b.py`.

## Data rules

No SOB data and no practice-set documents were used for training. HotpotQA passages that also appear in SOB were removed.

## Thanks

- CloudRift, for sponsoring the compute.
- Abhinav from Interfaze, for helping evaluate the model.
