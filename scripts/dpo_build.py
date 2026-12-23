"""Build on-policy DPO pairs from a (merged) SFT model.

For each sampled pool prompt: generate N answers at temperature T with vLLM, score each against the exact
ground truth (leaf-match fraction; invalid JSON = 0), and emit a pair
  chosen   = gold answer (compact JSON, exact labels)
  rejected = the worst-scoring sample (only when it scores < 1.0)
Output rows are pre-rendered for axolotl `rl: dpo` with `type: passthrough`:
  {"prompt": <chat-templated prompt, thinking off>, "chosen": "<json><|im_end|>", "rejected": "<json><|im_end|>"}

  python scripts/dpo_build.py --model runs/exp331_ch/out/merged --out data/dpo/d1.jsonl \
      --mix email_v1=1,inv_v1=1,stmt_v1=1,call_v1=1,meeting_v1=0.25 --n-prompts 1500 --samples 4 --gpu 0
"""
import argparse, json, os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{p}.{k}")
    elif isinstance(x, list):
        if not x:
            yield p, "__EMPTY_LIST__"
        for i, v in enumerate(x):
            yield from leaves(v, f"{p}[{i}]")
    else:
        yield p, x


def norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if isinstance(v, str):
        return " ".join(v.strip().lower().split())
    return v


def score(text, gt):
    try:
        pred = json.loads(text)
    except Exception:
        return 0.0
    if not isinstance(pred, dict):
        return 0.0
    g = list(leaves(gt))
    if not g:
        return 1.0
    pl = {p: norm(v) for p, v in leaves(pred)}
    hit = sum(pl.get(p, "__MISSING__") == norm(v) for p, v in g)
    extra = max(0, len(pl) - len(g))  # penalise invented keys a little
    return max(0.0, hit / len(g) - 0.02 * extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mix", required=True, help="src=weight,...  (data/pool/<src>.jsonl)")
    ap.add_argument("--n-prompts", type=int, default=1500)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-prompt-tokens", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", default="0")
    a = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rng = random.Random(a.seed)
    mix = {k: float(v) for k, v in (x.split("=") for x in a.mix.split(","))}
    tot = sum(mix.values())
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = []
    for src, w in mix.items():
        pool = [json.loads(l) for l in open(ROOT / "data" / "pool" / f"{src}.jsonl")]
        rng.shuffle(pool)
        rows += pool[: round(a.n_prompts * w / tot)]
    prompts, keep = [], []
    for r in rows:
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tok(p).input_ids) <= a.max_prompt_tokens:
            prompts.append(p)
            keep.append(r)
    print(f"prompts: {len(prompts)} (of {len(rows)})", flush=True)
    llm = LLM(model=a.model, max_model_len=a.max_prompt_tokens + 2048, gpu_memory_utilization=0.9,
              enable_prefix_caching=True, seed=a.seed)
    sp = SamplingParams(n=a.samples, temperature=a.temperature, top_p=0.95, max_tokens=2048)
    outs = llm.generate(prompts, sp)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_pairs, stats = 0, {"perfect_all": 0, "mean": 0.0}
    with open(a.out, "w") as f:
        for p, r, o in zip(prompts, keep, outs):
            gt = r["ground_truth"] if isinstance(r["ground_truth"], (dict, list)) else json.loads(r["ground_truth"])
            sc = [(score(c.text, gt), c.text) for c in o.outputs]
            stats["mean"] += sum(s for s, _ in sc) / len(sc)
            worst = min(sc, key=lambda x: x[0])
            if worst[0] >= 0.999:
                stats["perfect_all"] += 1
                continue
            chosen = r["answer"]
            f.write(json.dumps({"prompt": p, "chosen": chosen + "<|im_end|>", "rejected": worst[1].strip() + "<|im_end|>",
                                "src": r["tags"].get("src") if isinstance(r.get("tags"), dict) else None,
                                "rej_score": round(worst[0], 3)}, ensure_ascii=False) + "\n")
            n_pairs += 1
    print(json.dumps({"pairs": n_pairs, "all_perfect_prompts": stats["perfect_all"],
                      "mean_sample_score": round(stats["mean"] / max(1, len(prompts)), 4)}), flush=True)


if __name__ == "__main__":
    main()
