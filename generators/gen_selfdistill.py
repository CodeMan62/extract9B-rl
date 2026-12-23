"""Self-distilled pool (Agent B, idea from Agent A): run the BASE student greedily with the exact SOB eval prompt on
teacher-pool prompts; keep the student's own surface form wherever it is (loosely) right and only replace what is wrong
(nulls, schema violations, wrong structure / list lengths, wrong values). Minimizes style drift from SFT.

Target rules per row (teacher = verified pool answer, base = student greedy output):
  - base not a dict / fails schema / contains null / leaf-path set != teacher's  -> teacher answer   (fixed=True)
  - else per leaf: equal (case-insens) or loose match (token-F1 >= f1_keep)     -> base value
                   otherwise                                                     -> teacher value  (fixed=True if any)
  python generators/gen_selfdistill.py --pools teacher_v2_s1 --out selfdistill_v2 --gpu-util 0.45
"""
import argparse, copy, json, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "sob"))

PUNCT = re.compile(r"[^\w\s]")
ART = re.compile(r"\b(a|an|the)\b")


def toks(v):
    t = "null" if v is None else ("true" if v is True else "false" if v is False else str(v))
    t = ART.sub(" ", PUNCT.sub(" ", t.lower()))
    return t.split()


def tf1(a, b):
    ta, tb = Counter(toks(a)), Counter(toks(b))
    ov = sum((ta & tb).values())
    if not ov:
        return 0.0
    p, r = ov / sum(tb.values()), ov / sum(ta.values())
    return 2 * p * r / (p + r)


def flat(v, p=()):
    if isinstance(v, dict):
        o = {}
        for k, c in v.items():
            o.update(flat(c, p + (k,)))
        return o
    if isinstance(v, list):
        o = {}
        for i, c in enumerate(v):
            o.update(flat(c, p + (i,)))
        return o
    return {p: v}


def has_null(x):
    return x is None or (isinstance(x, dict) and any(has_null(v) for v in x.values())) or \
        (isinstance(x, list) and any(has_null(v) for v in x))


def setp(obj, path, val):
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=str(Path.home() / "models/Qwen3.5-4B"))
    ap.add_argument("--gpu-util", type=float, default=0.45)
    ap.add_argument("--f1-keep", type=float, default=0.5)
    a = ap.parse_args()
    from jsonschema import Draft7Validator
    from vllm import LLM, SamplingParams
    from sob.common.schema_utils import extract_json
    rows = [json.loads(l) for p in a.pools for l in open(ROOT / "data" / "pool" / f"{p}.jsonl")]
    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=a.gpu_util, trust_remote_code=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2048))
    st = Counter()
    with open(ROOT / "data" / "pool" / f"{a.out}.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            t = json.loads(r["answer"])
            u = r["user"]
            schema = json.loads(u[u.rindex("Respond with JSON matching this schema:\n") + 40:u.rindex("\n\nReturn ONLY")])
            b = extract_json(o.outputs[0].text)
            reason = None
            if not isinstance(b, dict):
                reason = "unparsed"
            elif has_null(b):
                reason = "null"
            elif not Draft7Validator(schema).is_valid(b):
                reason = "schema"
            elif set(flat(b)) != set(flat(t)):
                reason = "structure"
            if reason:
                target, nfix = t, -1
            else:
                target, nfix = copy.deepcopy(b), 0
                ft, fb = flat(t), flat(b)
                for p, tv in ft.items():
                    bv = fb[p]
                    if str(bv).strip().lower() == str(tv).strip().lower():
                        continue
                    if isinstance(tv, str) and isinstance(bv, str) and tf1(tv, bv) >= a.f1_keep:
                        st["leaf_kept_loose"] += 1
                        continue
                    setp(target, p, tv)
                    nfix += 1
                reason = "values" if nfix else "none"
            st[reason] += 1
            tags = dict(r["tags"], src=a.out, sd_reason=reason, fixed=reason != "none", base_exact=(b == t))
            f.write(json.dumps({**r, "id": r["id"] + "-sd", "answer": json.dumps(target, ensure_ascii=False),
                                "tags": tags}, ensure_ascii=False) + "\n")
    print("selfdistill", json.dumps(st))


if __name__ == "__main__":
    main()
