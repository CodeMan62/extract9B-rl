"""READ-ONLY experiment runner: experiment.yaml -> data -> axolotl train -> merge -> SOB dev eval -> summary.

  python scripts/run.py --exp lab/exps/exp007.yaml --gpu 1 [--stage quick|confirm]

stage quick   : sob-val text (eval.quick_n, default 400)
stage confirm : sob-val text 1000 + practice (text/image/audio)
Prints final lines:  score: X  val_acc: X  json_pass: X  train_min: X  status: ok|crash
"""
import argparse, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
VENV_TRAIN = ROOT / ".venv-train" / "bin"
VENV_VLLM = ROOT / ".venv-vllm" / "bin"
BASE_MODEL = str(Path.home() / "models/Qwen3.5-4B")


def sh(cmd, log, env=None, timeout=None):
    with open(log, "a") as f:
        f.write(f"\n$ {cmd}\n"); f.flush()
        return subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode


def build_data(exp, run_dir):
    """Sample from data/pool/<src>.jsonl per exp['data'] and render axolotl segments. Cached by hash."""
    d = exp["data"]
    key = hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
    cache = ROOT / "data" / "cache" / f"{key}.jsonl"
    if cache.exists():
        return cache, json.loads(cache.with_suffix(".meta.json").read_text())
    from transformers import AutoTokenizer
    from common.prompting import render_segments
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    rng = random.Random(d.get("seed", 0))
    total, mix = d["total_examples"], d["mix"]
    wsum = sum(mix.values())
    rows, meta = [], {"per_src": {}}
    for src, w in mix.items():
        if w <= 0:
            continue
        pool = [json.loads(l) for l in open(ROOT / "data" / "pool" / f"{src}.jsonl")]
        for k, allowed in (d.get("filters", {}).get(src) or {}).items():
            pool = [r for r in pool if r["tags"].get(k) in allowed]
        # tag upweighting: weight[tag][value] multiplies sampling probability
        weights = []
        for r in pool:
            wt = 1.0
            for tag, vals in (d.get("upweight") or {}).items():
                wt *= vals.get(str(r["tags"].get(tag)), 1.0)
            weights.append(wt)
        n = round(total * w / wsum)
        picked = rng.choices(pool, weights=weights, k=n) if d.get("with_replacement") else \
            [pool[i] for i in weighted_sample_noreplace(rng, weights, min(n, len(pool)))]
        rows += picked
        meta["per_src"][src] = len(picked)
    rng.shuffle(rows)
    max_tok = d.get("max_tokens", 16000)
    cache.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(cache, "w") as f:
        for r in rows:
            seg = render_segments(tok, r)
            if len(tok(seg["segments"][0]["text"] + seg["segments"][1]["text"]).input_ids) > max_tok:
                continue
            f.write(json.dumps(seg) + "\n"); kept += 1
    meta["kept"] = kept
    cache.with_suffix(".meta.json").write_text(json.dumps(meta))
    return cache, meta


def weighted_sample_noreplace(rng, weights, k):
    keyed = sorted(range(len(weights)), key=lambda i: -(rng.random() ** (1.0 / max(weights[i], 1e-9))))
    return keyed[:k]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--stage", default="challenge", choices=["quick", "confirm", "challenge"])
    a = p.parse_args()
    exp = yaml.safe_load(open(a.exp))
    name = Path(a.exp).stem + {"quick": "", "confirm": "_confirm", "challenge": "_ch"}[a.stage]
    run_dir = ROOT / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    (run_dir / "experiment.yaml").write_text(open(a.exp).read())
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PATH=f"{VENV_TRAIN}:{os.environ.get('PATH', '')}")
    t0 = time.time()
    res = {"exp": name, "stage": a.stage, "status": "crash"}
    try:
        cfg = yaml.safe_load(open(ROOT / "configs" / "base_axolotl.yaml"))
        out = run_dir / "out"
        if exp.get("eval_model"):  # eval-only: score an existing merged model (e.g. a weight soup)
            data = Path("eval_only")
            res["data"] = {"eval_model": exp["eval_model"]}
        elif exp.get("dpo"):  # preference stage on top of an SFT model: exp.dpo = {data: <pairs.jsonl>, base_model: <merged sft>}
            d = exp["dpo"]
            data = Path(d["data"]) if Path(d["data"]).is_absolute() else ROOT / d["data"]
            res["data"] = {"dpo_pairs": sum(1 for _ in open(data)), "base_model": d["base_model"]}
            cfg["base_model"] = d["base_model"] if Path(d["base_model"]).is_absolute() else str(ROOT / d["base_model"])
            cfg["rl"] = "dpo"
            cfg["dpo_beta"] = d.get("beta", 0.1)
            cfg["datasets"] = [{"path": str(data), "type": "passthrough", "ds_type": "json", "split": "train"}]
            cfg.pop("plugins", None)  # CCE plugin targets the SFT loss path
            cfg.pop("cut_cross_entropy", None)
        elif exp.get("grpo"):
            data = Path("grpo")
            res["data"] = {"grpo": exp["grpo"]}
        else:
            data, meta = build_data(exp, run_dir)
            res["data"] = meta
            cfg["datasets"][0]["path"] = str(data)
        cfg.update(exp.get("train") or {})
        cfg["output_dir"], cfg["dataset_prepared_path"] = str(out), str(ROOT / "data" / "prepared" / (data.stem + ("_dpo" if exp.get("dpo") else "")))
        (run_dir / "axolotl.yaml").write_text(yaml.safe_dump(cfg))
        tt = time.time()
        if exp.get("eval_model"):
            rc = 0
        elif exp.get("grpo"):
            gs = str(a.gpu).split(",")
            genv = dict(env, CUDA_VISIBLE_DEVICES=gs[0], GRPO_SERVER_GPU=gs[-1])
            rc = sh(f"{ROOT}/.venv-grpo/bin/python {ROOT}/scripts/grpo_train.py --exp {run_dir}/experiment.yaml --out {out}", log, genv,
                    timeout=exp.get("max_train_min", 40) * 60)
        else:
            rc = sh(f"{VENV_TRAIN}/axolotl train {run_dir}/axolotl.yaml", log, env, timeout=exp.get("max_train_min", 40) * 60)
        res["train_min"] = round((time.time() - tt) / 60, 1)
        if rc != 0:
            raise RuntimeError(f"train rc={rc}")
        model = out
        if exp.get("eval_model"):
            model = Path(exp["eval_model"]) if Path(exp["eval_model"]).is_absolute() else ROOT / exp["eval_model"]
        elif exp.get("grpo"):
            model = out / "merged"
        elif cfg.get("adapter"):
            rc = sh(f"{VENV_TRAIN}/axolotl merge-lora {run_dir}/axolotl.yaml --lora-model-dir={out}", log, env)
            if rc != 0:
                raise RuntimeError(f"merge rc={rc}")
            model = out / "merged"
        ev = run_dir / "eval"
        py = f"{VENV_VLLM}/python {ROOT}/eval/sob_eval.py"
        qn = (exp.get("eval") or {}).get("quick_n", 400)
        if a.stage == "challenge":
            dev = ROOT / "data" / "dev"
            groups = {"text": ["email_dev"], "image": ["inv_dev", "stmt_dev"], "audio": ["call_dev", "meeting_dev50"]}
            jobs = []
            for m, names in groups.items():
                paths = ",".join(str(dev / f"{n}.jsonl") for n in names if (dev / f"{n}.jsonl").exists())
                if paths:
                    jobs.append(f"infer --model {model} --run {ev} --modality {m} --source jsonl --path {paths} --max-model-len 65536")
            jobs += [f"infer --model {model} --run {ev}_practice --modality {m} --source practice --max-model-len 65536"
                     for m in ("text", "image", "audio")]
            for j in jobs:
                if sh(f"{py} {j}", log, env) != 0:
                    raise RuntimeError(f"eval failed: {j}")
            for r in (ev, Path(f"{ev}_practice")):
                sh(f"{py} score --run {r} --weighting count", log, env)
            s = json.loads((ev / "score.json").read_text())
            pr = json.loads((Path(f"{ev}_practice") / "score.json").read_text())
            res.update(status="ok", score=round(s["overall_raw"], 4), practice=round(pr["overall_raw"], 4),
                       dev_val_acc={m: d.get("val_acc") for m, d in s["per_modality"].items()},
                       practice_val_acc={m: d.get("val_acc") for m, d in pr["per_modality"].items()},
                       json_pass=round(s.get("json_pass", 0), 4), model=str(model))
            raise StopIteration
        jobs = [f"infer --model {model} --run {ev} --modality text --source sob-val --limit {qn if a.stage == 'quick' else 1000}"]
        if a.stage == "confirm":
            jobs += [f"infer --model {model} --run {ev}_practice --modality {m} --source practice --max-model-len 65536" for m in ("text", "image", "audio")]
        for j in jobs:
            if sh(f"{py} {j}", log, env) != 0:
                raise RuntimeError(f"eval failed: {j}")
        sh(f"{py} score --run {ev}", log, env)
        s = json.loads((ev / "score.json").read_text())
        res.update(status="ok", score=round(s["overall_raw"], 4), val_acc=round(s.get("val_acc", 0), 4),
                   json_pass=round(s.get("json_pass", 0), 4), perfect=round(s.get("perfect", 0), 4),
                   faithful=round(s.get("faithful", 0), 4), model=str(model))
        if a.stage == "confirm":
            sh(f"{py} score --run {ev}_practice", log, env)
            res["practice"] = json.loads((Path(f"{ev}_practice") / "score.json").read_text())["overall_raw"]
    except StopIteration:
        pass
    except Exception as e:  # noqa: BLE001
        res["error"] = str(e)[:300]
    res["total_min"] = round((time.time() - t0) / 60, 1)
    (run_dir / "result.json").write_text(json.dumps(res, indent=2))
    for k in ("score", "practice", "dev_val_acc", "practice_val_acc", "val_acc", "json_pass", "perfect", "faithful", "train_min", "total_min", "status", "error"):
        if k in res:
            print(f"{k}: {res[k]}")


if __name__ == "__main__":
    main()
