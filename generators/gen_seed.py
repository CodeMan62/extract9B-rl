"""Cheap non-SOB pool: HotpotQA train passages + their human question/answer, wrapped in simple schemas.
No model needed. Output data/pool/hotpot_seed.jsonl.  python generators/gen_seed.py [--n 20000]"""
import argparse, json, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.prompting import pool_record  # noqa: E402

SCHEMAS = [
    lambda q, a: ({"type": "object", "properties": {"answer": {"type": "string", "description": "The answer to the question."}}, "required": ["answer"]}, {"answer": a}),
    lambda q, a: ({"type": "object", "properties": {"answer": {"type": "string", "description": "Short answer extracted from the context."},
                   "is_yes_no": {"type": "boolean", "description": "Whether the question is a yes/no question."}}, "required": ["answer", "is_yes_no"]},
                  {"answer": a, "is_yes_no": a.lower() in ("yes", "no")}),
]
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=20000); ap.add_argument("--offset", type=int, default=60000)
a = ap.parse_args()
rng = random.Random(0)
src = [json.loads(l) for l in open(ROOT / "data" / "contexts" / "hotpot.jsonl")][a.offset:a.offset + a.n]
out = ROOT / "data" / "pool"; out.mkdir(parents=True, exist_ok=True)
with open(out / "hotpot_seed.jsonl", "w") as f:
    for i, r in enumerate(src):
        schema, ans = rng.choice(SCHEMAS)(r["seed_question"], r["seed_answer"])
        tags = {"src": "hotpot_seed", "schema_cx": "easy", "qdiff": r["level"], "qtype": r["type"], "has_null": False, "ctx_chars": len(r["context"])}
        f.write(json.dumps(pool_record(f"seed-{i}", r["context"], r["seed_question"], schema, ans, tags)) + "\n")
print("hotpot_seed rows:", len(src))
