"""READ-ONLY. Builds NON-SOB training contexts (challenge rule: any dataset except SOB itself).

Source: original HotpotQA train (distractor) from hotpotqa/hotpot_qa.
Decontamination: drop every HotpotQA id that SOB uses in ANY split (train/validation/test) and any context
string equal to an SOB context. SOB is only read here to exclude its items, never as training data.
Output: data/contexts/hotpot.jsonl  {id, context, seed_question, seed_answer, level, type}
"""
import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / "data" / "contexts"
out.mkdir(parents=True, exist_ok=True)

sob_ids, sob_ctx = set(), set()
for split in ("train", "validation", "test"):
    d = load_dataset("interfaze-ai/sob", split=split)
    sob_ids |= set(d["source_id"])
    sob_ctx |= set(d["context"])

hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="train")
rows, drop = [], 0
for r in hp:
    if r["id"] in sob_ids:
        drop += 1
        continue
    # SOB format: "Title: " + sentences joined with " " (HotpotQA sentences keep their leading space)
    paras = [f"{t}: {' '.join(s)}".rstrip() for t, s in zip(r["context"]["title"], r["context"]["sentences"])]
    ctx = "\n\n".join(paras)
    if ctx in sob_ctx:
        drop += 1
        continue
    rows.append({"id": r["id"], "context": ctx, "seed_question": r["question"], "seed_answer": r["answer"],
                 "level": r["level"], "type": r["type"]})
random.Random(0).shuffle(rows)
with open(out / "hotpot.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(f"hotpot contexts: {len(rows)} kept, {drop} dropped (in SOB)")
