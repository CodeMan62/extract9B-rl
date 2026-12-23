"""Teacher generator v3 (= v2 + format:date ISO fields, softer span rule) (Agent B): SOB-*style* extraction tasks over REAL non-SOB contexts (HotpotQA train, SOB ids removed).
No SOB data is read here; the style rules below come from aggregate error analysis of the base model (lab/findings.md):
  - schemas: object root, every property required, additionalProperties:false at EVERY object, single non-null types,
    every field has a description  -> teaches "never output null; fill every field with the best value of the right type"
    (base model's #1 json_pass killer is emitting null into non-nullable fields).
  - values: shortest exact span copied from context (keeps capitalization), integers as JSON ints, booleans as bools.
  - arrays: exactly the items the context supports (list-length mismatch zeroes val_acc via the coverage gate).
  - question: the HotpotQA question itself most of the time, schema = answer + related supporting fields.

Pass 1 (teacher, temp 0.7): question/schema/answer.  Pass 2 (teacher, temp 0, SOB eval prompt): blind answer.
Keep iff: schema is valid draft-07, pass-1 answer validates, no nulls, pass-2 validates, leaf agreement >= min_agree.
Target = pass-1 answer (or pass-2 with --target blind). Writes in chunks (append) so early batches are usable.

  python generators/gen_tasks_v2.py --model ~/models/Qwen3.6-35B-A3B-FP8 --offset 0 --n 3000 --chunk 500 --out teacher_v2
"""
import argparse, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "sob"))
from common.prompting import pool_record, user_message, SYSTEM_PROMPT  # noqa: E402

GEN_PROMPT = """You create training tasks for a structured-extraction model.
Given the CONTEXT{qhint}, produce a question, a JSON Schema (draft-07) for the answer, and the correct answer JSON.

Schema rules (follow exactly):
- Root is {{"type": "object", "properties": {{...}}, "required": [...], "additionalProperties": false}}.
- EVERY object (root and nested) lists ALL of its properties in "required" and has "additionalProperties": false.
- Every property has a single "type" (string, integer, number, boolean, object or array) and a short "description". NEVER use null or type lists.
- Arrays have "items" with a full sub-schema (string items, or objects following the same rules).
- Use snake_case property names that describe the content (e.g. "film_title", "director_birth_year", "is_same_nationality").
- Complexity: {cx}
- Every field MUST be answerable from the context. Do not ask for anything the context does not state.

Answer rules:
- String values: a concise exact span from the context (typically 1-4 words) that fully answers the field, keeping the context's spelling and capitalization and any article that is part of a name (e.g. "Nico Hulkenberg", not "German racing driver Nico Hulkenberg"; "The Beatles"). No explanations inside values.
- Years, counts, ages -> JSON integers when the field type is integer. Yes/no facts -> JSON booleans.
- Dates: if the schema has at least one date field, give about half of date fields "format": "date" and an ISO value "YYYY-MM-DD"; date fields without "format" copy the date exactly as written in the context (e.g. "17 December 2010").
- Arrays contain exactly the items the context supports - no more, no fewer.
{seed}
Return ONLY a JSON object: {{"question": str, "json_schema": object, "answer": object}}

CONTEXT:
{ctx}"""

CX = {
    "medium": "medium = 3-6 leaf fields, with one nested object or one array of strings.",
    "hard": "hard = 6-12 leaf fields, with nested objects and/or an array of objects (2-4 items), and at least one integer or boolean field.",
}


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


def has_null(x):
    if x is None:
        return True
    if isinstance(x, dict):
        return any(has_null(v) for v in x.values())
    if isinstance(x, list):
        return any(has_null(v) for v in x)
    return False


def schema_ok(s):
    """SOB-style structural rules (non-null single types, required=all, additionalProperties false)."""
    if not isinstance(s, dict):
        return False
    t = s.get("type")
    if not isinstance(t, str) or t == "null":
        return False
    if t == "object":
        props = s.get("properties")
        if not isinstance(props, dict) or not props:
            return False
        s["required"] = list(props.keys())  # normalize
        s["additionalProperties"] = False
        return all(schema_ok(v) for v in props.values())
    if t == "array":
        return schema_ok(s.get("items"))
    return True


def verbatim_frac(ans, ctx):
    lc = ctx.lower()
    strs = [v for v in leaves(ans).values() if isinstance(v, str)]
    if not strs:
        return 1.0
    return sum(1 for v in strs if v.lower() in lc) / len(strs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--out", default="teacher_v2")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--min-agree", type=float, default=0.9)
    ap.add_argument("--q-seed-frac", type=float, default=0.85, help="use the HotpotQA question verbatim")
    ap.add_argument("--target", default="author", choices=["author", "blind"])
    ap.add_argument("--contexts", default="hotpot")
    ap.add_argument("--gpu-util", type=float, default=0.92)
    a = ap.parse_args()
    from jsonschema import Draft7Validator, FormatChecker
    FC = FormatChecker()
    from vllm import LLM, SamplingParams
    rng = random.Random(a.seed + a.offset)
    src = [json.loads(l) for l in open(ROOT / "data" / "contexts" / f"{a.contexts}.jsonl")][a.offset:a.offset + a.n]
    llm = LLM(model=a.model, max_model_len=16384, gpu_memory_utilization=a.gpu_util, trust_remote_code=True,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tok = llm.get_tokenizer()

    def chat(user, system=None):
        m = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    outp = ROOT / "data" / "pool" / f"{a.out}.jsonl"
    stats = {"generated": 0, "parsed": 0, "schema_ok": 0, "verified": 0}
    kept = sum(1 for _ in open(outp)) if outp.exists() else 0
    for c0 in range(0, len(src), a.chunk):
        specs = []
        for r in src[c0:c0 + a.chunk]:
            use_q = rng.random() < a.q_seed_frac
            cx = rng.choice(["medium", "hard", "hard"])
            if use_q:
                qhint = " and the QUESTION below"
                seed = (f"- QUESTION (use it verbatim as \"question\"): {r['seed_question']}\n"
                        f"- Its verified answer is {r['seed_answer']!r}. The schema must capture this answer plus related "
                        f"supporting facts from the context (entities, dates, places, counts, comparisons).")
            else:
                qhint, seed = "", "- Write a natural multi-hop question that combines facts from at least two paragraphs."
            specs.append((r, cx, use_q, chat(GEN_PROMPT.format(cx=CX[cx], qhint=qhint, seed=seed, ctx=r["context"]))))
        outs = llm.generate([s[3] for s in specs], SamplingParams(temperature=0.7, top_p=0.95, max_tokens=2500))
        tasks = []
        for (r, cx, use_q, _), o in zip(specs, outs):
            stats["generated"] += 1
            t = parse(o.outputs[0].text)
            if not (t and isinstance(t.get("json_schema"), dict) and isinstance(t.get("answer"), dict) and t.get("question")):
                continue
            stats["parsed"] += 1
            if use_q:
                t["question"] = r["seed_question"]
            s = t["json_schema"]
            try:
                if not schema_ok(s) or s.get("type") != "object":
                    continue
                Draft7Validator.check_schema(s)
                if has_null(t["answer"]) or not Draft7Validator(s, format_checker=FC).is_valid(t["answer"]):
                    continue
            except Exception:  # noqa: BLE001
                continue
            stats["schema_ok"] += 1
            tasks.append((r, cx, use_q, t))
        ver = llm.generate([chat(user_message(r["context"], t["question"], t["json_schema"]), SYSTEM_PROMPT)
                            for r, _, _, t in tasks], SamplingParams(temperature=0.0, max_tokens=2048))
        with open(outp, "a") as f:
            for (r, cx, use_q, t), v in zip(tasks, ver):
                b = parse(v.outputs[0].text)
                if b is None or has_null(b) or not Draft7Validator(t["json_schema"], format_checker=FC).is_valid(b):
                    continue
                ag = agree(t["answer"], b)
                if ag < a.min_agree:
                    continue
                stats["verified"] += 1
                ans = t["answer"] if a.target == "author" else b
                nl = len(leaves(ans))
                tags = {"src": a.out, "ctx_src": a.contexts, "schema_cx": cx, "qdiff": r.get("level", "medium"),
                        "qtype": r.get("type"), "q_from_seed": use_q, "has_null": False, "ctx_chars": len(r["context"]),
                        "n_leaves": nl, "agree": round(ag, 3), "verbatim": round(verbatim_frac(ans, r["context"]), 2),
                        "has_array": "[" in "".join(leaves(ans).keys()),
                        "has_fmt_date": '"format": "date"' in json.dumps(t["json_schema"])}
                f.write(json.dumps(pool_record(f"{a.out}-{a.offset}-{kept}", r["context"], t["question"], t["json_schema"],
                                               ans, tags), ensure_ascii=False) + "\n")
                kept += 1
        print(f"[chunk {c0}] {json.dumps(stats)} kept_total={kept}", flush=True)
    print(f"DONE {json.dumps(stats)} kept_total={kept}")


if __name__ == "__main__":
    main()
