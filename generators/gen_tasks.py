"""Teacher generator: extraction tasks over REAL non-SOB contexts (data/contexts/<name>.jsonl), self-verified.
Challenge rule: no SOB data in training. Contexts come from scripts/prepare_contexts.py (HotpotQA train, SOB ids removed).

Pass 1 (teacher, temp 0.7): given a context, invent a question + JSON schema (+ answer) in SOB style.
Pass 2 (teacher, temp 0, SOB prompt): answer the generated task blind; keep only if it matches pass-1 answer
on >= 90% of leaf values (exact). Output -> data/pool/<out>.jsonl (pool_record format).

  python generators/gen_tasks.py --model ~/models/Qwen3.6-35B-A3B-FP8 --n 4000 --out teacher_tasks --gpu 2
"""
import argparse, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "sob"))
from common.prompting import pool_record, user_message, SYSTEM_PROMPT  # noqa: E402

GEN_PROMPT = """You create training tasks for a structured-extraction model.
Given the CONTEXT, write ONE question that requires reading the context (prefer multi-hop / combining facts),
a JSON Schema (draft-07, type object) for the answer, and the correct answer JSON.
Requirements:
- Schema complexity: {cx}. medium = 4-8 fields incl. one nested object or array; hard = 8-15 fields, nested arrays of objects, enums, numbers, booleans, dates.
- Every property has "type" and a short "description". Use "required" for all properties. Allow null via ["string","null"] for facts the context may not state.
- {null_rule}
- Values must be copied or minimally normalized from the context. No outside knowledge.
{seed}
Return ONLY a JSON object: {{"question": str, "json_schema": object, "answer": object}}

CONTEXT:
{ctx}"""


def leaves(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(leaves(v, f"{p}.{k}"))
        return out
    if isinstance(x, list):
        out = {}
        for i, v in enumerate(x):
            out.update(leaves(v, f"{p}[{i}]"))
        return out
    return {p: x}


def agree(a, b):
    la, lb = leaves(a), leaves(b)
    if not la:
        return 0.0
    return sum(1 for k, v in la.items() if k in lb and str(lb[k]).strip().lower() == str(v).strip().lower()) / max(len(la), len(lb))


def parse(txt):
    txt = txt.strip()
    s, e = txt.find("{"), txt.rfind("}")
    try:
        return json.loads(txt[s:e + 1])
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--out", default="teacher_tasks")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--null-frac", type=float, default=0.15)
    ap.add_argument("--min-agree", type=float, default=0.9)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--contexts", default="hotpot")
    ap.add_argument("--offset", type=int, default=0, help="slice start in contexts file (use disjoint slices per run)")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    rng = random.Random(a.seed)
    src = [json.loads(l) for l in open(ROOT / "data" / "contexts" / f"{a.contexts}.jsonl")]
    src = src[a.offset:a.offset + a.n]
    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=0.92, trust_remote_code=True,
              tensor_parallel_size=a.tp, limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()

    def chat(user, system=None):
        m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    specs = []
    for r in src:
        c = r["context"]
        seed = (f"- Anchor: a verified question about this context is {r['seed_question']!r} with answer "
                f"{r['seed_answer']!r}. Build your question around this fact (you may extend it with more fields)."
                if r.get("seed_question") and rng.random() < 0.7 else "")
        cx = rng.choice(["medium", "hard", "hard"])
        nul = rng.random() < a.null_frac
        rule = ("Include 1-2 fields whose answer is NOT in the context; their correct value is null."
                if nul else "All requested facts must be answerable from the context.")
        specs.append((c, cx, nul, chat(GEN_PROMPT.format(cx=cx, null_rule=rule, ctx=c, seed=seed))))
    outs = llm.generate([s[3] for s in specs], SamplingParams(temperature=0.7, top_p=0.95, max_tokens=3000))
    tasks = []
    for (c, cx, nul, _), o in zip(specs, outs):
        t = parse(o.outputs[0].text)
        if t and isinstance(t.get("json_schema"), dict) and isinstance(t.get("answer"), dict) and t.get("question"):
            tasks.append((c, cx, nul, t))
    ver = llm.generate([chat(user_message(c, t["question"], t["json_schema"]), SYSTEM_PROMPT) for c, _, _, t in tasks],
                       SamplingParams(temperature=0.0, max_tokens=2048))
    kept = 0
    with open(ROOT / "data" / "pool" / f"{a.out}.jsonl", "w") as f:
        for (c, cx, nul, t), v in zip(tasks, ver):
            b = parse(v.outputs[0].text)
            if b is None or agree(t["answer"], b) < a.min_agree:
                continue
            tags = {"src": a.out, "ctx_src": a.contexts, "schema_cx": cx, "qdiff": "hard" if cx == "hard" else "medium",
                    "has_null": nul, "ctx_chars": len(c)}
            f.write(json.dumps(pool_record(f"{a.out}-{kept}", c, t["question"], t["json_schema"], t["answer"], tags)) + "\n")
            kept += 1
    print(f"generated={len(specs)} parsed={len(tasks)} kept_after_verify={kept}")


if __name__ == "__main__":
    main()
