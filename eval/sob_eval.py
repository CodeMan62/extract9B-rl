"""SOB evaluation harness (READ-ONLY for autoresearch agents).

Runs official SOB inference prompts (sob.providers.vllm) + official evaluate.py,
then computes the leaderboard Overall exactly like scripts/build_leaderboard.py.

Usage (one modality per process so modalities can run on different GPUs):
  python eval/sob_eval.py infer --model PATH --run RUN_DIR --modality text [--limit N] [--split test]
  python eval/sob_eval.py score --run RUN_DIR

RUN_DIR layout:
  responses/response_<tag>[_image|_audio].jsonl
  evaluation/<modality>/<tag>/eval_summary.json
  score.json
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOB = ROOT / "third_party" / "sob"
sys.path.insert(0, str(SOB))
TAG = "model"

# Leaderboard constants (scripts/build_leaderboard.py)
W = {"text": 13054, "image": 602, "audio": 343}
N = {"text": 5000, "image": 209, "audio": 115}
METRICS = ["leaf_value_em", "value_token_f1", "schema_compliance",
           "hier_path_recall", "path_set_f1", "type_precision"]
NAMES = {"leaf_value_em": "val_acc", "value_token_f1": "faithful", "schema_compliance": "json_pass",
         "hier_path_recall": "path_recall", "path_set_f1": "struct_cov", "type_precision": "type_safety",
         "strict_json_em": "perfect"}


def infer(a):
    from utils.config import InferenceConfig
    from sob.data_loader import load_data
    from sob.providers.vllm import run as vllm_run
    from sob.common.serialization import build_eval_record, write_jsonl

    util = os.environ.get("SOB_GPU_UTIL")  # optional: share a GPU (does not affect scoring)
    if util:
        import functools
        import sob.providers.vllm as pv
        pv.LLM = functools.partial(pv.LLM, gpu_memory_utilization=float(util))
    cfg = InferenceConfig()
    cfg.provider, cfg.modality, cfg.model_id = "vllm", a.modality, a.model
    cfg.max_model_len = a.max_model_len
    if os.environ.get("SOB_THINKING"):  # experiment only: let the model think (default harness disables it)
        cfg.disable_thinking = False
    if os.environ.get("SOB_MAX_TOKENS"):
        cfg.max_tokens = int(os.environ["SOB_MAX_TOKENS"])
    cfg.sentence_transformer_model = "sentence-transformers/all-MiniLM-L6-v2"
    if a.source == "sob":
        records = list(load_data(cfg))
    elif a.source == "sob-val":  # text only; drop contexts that also appear in SOB test
        import sob.data_loader as dl
        dl.MODALITY_DATASET["text"] = {"config_name": None, "split": "validation"}
        from datasets import load_dataset
        test_ctx = set(load_dataset("interfaze-ai/sob", split="test")["context"])
        records = [r for r in load_data(cfg) if r["context"] not in test_ctx]
    elif a.source == "practice":  # interfaze-ai/system-one-extraction; modality text=default, image, audio
        from datasets import load_dataset, concatenate_datasets
        from sob.common.tokenize import add_difficulty_weight
        dd = load_dataset("interfaze-ai/system-one-extraction", "default" if a.modality == "text" else a.modality)
        ds = concatenate_datasets(list(dd.values()))
        records = [dict(r, record_id=f"practice-{a.modality}-{i}") for i, r in enumerate(add_difficulty_weight(ds))]
    elif a.source == "jsonl":  # our synthetic dev sets (docgen rows)
        from sob.common.tokenize import add_difficulty_weight  # noqa: F401
        records = []
        for path in a.path.split(","):
            for i, l in enumerate(open(path)):
                r = json.loads(l)
                cx = r.get("tags", {}).get("schema_cx", "hard")
                records.append({"record_id": f"{Path(path).stem}-{i}", "context": r["context"], "question": r["question"],
                                "json_schema": json.dumps(r["json_schema"]), "ground_truth": json.dumps(r["ground_truth"]),
                                "schema_complexity": cx, "difficulty_weight": {"easy": 1, "medium": 2, "hard": 3}[cx],
                                "layout": r.get("tags", {}).get("layout")})
    if a.limit:
        # deterministic stratified-ish subset: every k-th record
        k = max(1, len(records) // a.limit)
        records = records[::k][: a.limit]
    t0 = time.time()
    tuples = vllm_run(records, cfg)
    wall = time.time() - t0
    out = [build_eval_record(record=r, candidate=c, model_id=TAG, modality=a.modality,
                             input_tokens=i, output_tokens=o, avg_time=t)
           for (r, c, i, o, t) in tuples]
    suffix = "" if a.modality == "text" else f"_{a.modality}"
    run = Path(a.run)
    resp = run / "responses" / f"response_{TAG}{suffix}.jsonl"
    write_jsonl(resp, out)
    (run / f"timing_{a.modality}.json").write_text(json.dumps(
        {"n": len(out), "wall_s": wall, "s_per_record_batched": wall / max(1, len(out))}))
    subprocess.run([sys.executable, "evaluate.py", str(resp.resolve()), "--output-root",
                    str((run / "evaluation").resolve()), "--modality", a.modality,
                    "--bootstrap-samples", "100"], cwd=SOB, check=True)


def score(a):
    run = Path(a.run)
    Wt = dict(W)
    if getattr(a, "weighting", "sob") == "count":
        for m in W:
            tp = run / f"timing_{m}.json"
            Wt[m] = json.loads(tp.read_text())["n"] if tp.exists() else 0
    per, used = {}, {}
    for m in W:
        p = run / "evaluation" / m / TAG / "eval_summary.json"
        if p.exists():
            s = json.loads(p.read_text())
            per[m] = {k: v["mean"] for k, v in s["summary"]["overall_weighted"]["metrics"].items()}
            used[m] = s.get("summary", {}).get("overall_weighted", {}).get("n") or None
    agg = {}
    for k in METRICS + ["strict_json_em"]:
        mods = [m for m in per if k in per[m] and not (k == "strict_json_em" and m == "audio")]
        if mods:
            agg[k] = sum(per[m][k] * Wt[m] for m in mods) / max(1e-9, sum(Wt[m] for m in mods))
    raw = sum(agg.values()) / len(agg) if agg else 0.0
    coverage = sum(N[m] for m in per) / sum(N.values())
    res = {"overall_raw": raw, "overall_full_coverage": raw * coverage,
           "modalities": list(per), **{NAMES[k]: v for k, v in agg.items()},
           "per_modality": {m: {NAMES.get(k, k): round(v, 4) for k, v in d.items() if k in NAMES}
                            for m, d in per.items()}}
    for m in W:
        tp = run / f"timing_{m}.json"
        if tp.exists():
            res.setdefault("timing", {})[m] = json.loads(tp.read_text())
    (run / "score.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(f"score: {raw:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("infer")
    i.add_argument("--model", required=True)
    i.add_argument("--run", required=True)
    i.add_argument("--modality", required=True, choices=list(W))
    i.add_argument("--limit", type=int, default=0)
    i.add_argument("--source", default="sob", choices=["sob", "sob-val", "practice", "jsonl"])
    i.add_argument("--path", default="", help="comma-separated jsonl files for --source jsonl")
    i.add_argument("--max-model-len", type=int, default=32768)
    s = sp.add_parser("score")
    s.add_argument("--run", required=True)
    s.add_argument("--weighting", default="sob", choices=["sob", "count"])
    a = p.parse_args()
    infer(a) if a.cmd == "infer" else score(a)
