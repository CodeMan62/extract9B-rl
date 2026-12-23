"""Final checks for exp391 + reference-calc template v4 on Modal (volume ig-9b).

  - census:   how many public SOB / practice prompts the template adds reference calculations to (CPU)
  - fullsob:  full public SOB (text 5000 / image 209 / audio 115), official harness, 1xH100 per job
  - latency:  vLLM OpenAI server, sequential single requests, json_object, no template kwargs (eval/latency.py)

  modal deploy modal_app/final9b.py
  python modal_app/final9b.py            # spawns `driver` (runs on Modal, laptop-independent)
"""
import json
import os
import subprocess
from pathlib import Path

import modal

APP = os.environ.get("IG_APP", "ig-9b-final")
app = modal.App(APP)
vol = modal.Volume.from_name("ig-9b")
HERE = Path(__file__).resolve().parents[1]
MODEL = "/vol/final/exp391_tpl4"
TAG = "exp391tpl4"

eval_image = (  # identical build steps to train9b.eval_image -> cached image
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("vllm==0.35.0", "datasets", "pandas", "jsonschema", "pydantic", "python-dotenv", "pyarrow", "tqdm",
                    "huggingface_hub[hf_transfer]", "pyyaml")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf"})
    .add_local_dir(HERE / "third_party/sob", "/root/ig/third_party/sob", ignore=["data/**", ".git/**", "**/*.png", "**/*.pdf"])
    .add_local_dir(HERE / "eval", "/root/ig/eval")
    .add_local_dir(HERE / "common", "/root/ig/common")
)
ROOT = "/root/ig"


def _sh(cmd):
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True).returncode


@app.function(image=eval_image, volumes={"/vol": vol}, cpu=4, memory=16384, timeout=30 * 60)
def census(model: str = MODEL):
    """Render every prompt with the model's chat template; count those that get a reference-calculations block."""
    import sys
    vol.reload()
    sys.path.insert(0, f"{ROOT}/third_party/sob")
    from datasets import load_dataset, concatenate_datasets
    from transformers import AutoTokenizer
    from sob.common.prompts import SYSTEM_PROMPT
    tok = AutoTokenizer.from_pretrained(model)
    sets = {"sob_text": ("interfaze-ai/sob", None, "test"), "sob_image": ("interfaze-ai/sob", "image", "train"),
            "sob_audio": ("interfaze-ai/sob", "audio", "train")}
    out = {}
    for name, (repo, cfg, split) in sets.items():
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        fired = []
        for i, r in enumerate(ds):
            sch = json.loads(r["json_schema"]) if isinstance(r["json_schema"], str) else r["json_schema"]
            user = (f"Context:\n{r['context']}\n\nQuestion: {r['question']}\n\n"
                    f"Respond with JSON matching this schema:\n{json.dumps(sch, indent=2)}\n\nReturn ONLY the JSON object.\n\n")
            p = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if "Reference calculations" in p:
                fired.append(i)
        out[name] = {"n": len(ds), "fired": len(fired), "fired_idx": fired[:200]}
        print(name, out[name]["n"], "fired", len(fired), flush=True)
    for cfg in ("default", "image", "audio"):
        ds = concatenate_datasets(list(load_dataset("interfaze-ai/system-one-extraction", cfg).values()))
        n = sum("Reference calculations" in tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": f"Context:\n{r['context']}\n\nQuestion: {r['question']}\n\nRespond with JSON matching this schema:\n"
                                         f"{json.dumps(json.loads(r['json_schema']) if isinstance(r['json_schema'], str) else r['json_schema'], indent=2)}"
                                         f"\n\nReturn ONLY the JSON object.\n\n"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in ds)
        out[f"practice_{cfg}"] = {"n": len(ds), "fired": n}
        print("practice", cfg, len(ds), "fired", n, flush=True)
    Path("/vol/eval").mkdir(exist_ok=True)
    Path("/vol/eval/sob_census_tpl4.json").write_text(json.dumps(out, indent=1))
    vol.commit()
    return {k: {"n": v["n"], "fired": v["fired"]} for k, v in out.items()}


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="H100", cpu=8, memory=65536, timeout=70 * 60)
def fullsob(model: str = MODEL, tag: str = TAG, mods: str = "text"):
    vol.reload()
    rc = {}
    for m in mods.split(","):
        rc[m] = _sh(f"cd {ROOT} && python eval/sob_eval.py infer --model {model} --run /vol/eval/fullsob_{tag} "
                    f"--modality {m} --source sob --max-model-len 65536")
    vol.commit()
    return rc


def _latency(model, n):
    vol.reload()
    rc = _sh(f"cd {ROOT} && python eval/latency.py --model {model} --gpu 0 --n {n} --response-format json_object "
             f"--max-model-len 65536 > /tmp/lat.json")
    txt = Path("/tmp/lat.json").read_text()
    print(txt)
    if rc:
        _sh(f"tail -40 {ROOT}/logs/latency_server_8011.log")
    try:
        return json.loads(txt[txt.index("{"):])
    except Exception:  # noqa: BLE001
        return {"rc": rc, "out": txt[-2000:]}


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="H100", cpu=8, memory=65536, timeout=30 * 60)
def latency_h100(model: str = MODEL, n: int = 60):
    return _latency(model, n)


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="L40S", cpu=8, memory=65536, timeout=30 * 60)
def latency_l40s(model: str = MODEL, n: int = 60):
    return _latency(model, n)


if os.environ.get("IG_RTX"):
    @app.function(image=eval_image, volumes={"/vol": vol}, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=30 * 60)
    def latency_rtx6000(model: str = MODEL, n: int = 60):
        return _latency(model, n)


@app.function(image=eval_image, volumes={"/vol": vol}, cpu=2, memory=8192, timeout=90 * 60)
def driver(model: str = MODEL, tag: str = TAG):
    lat = [latency_h100.spawn(model), latency_l40s.spawn(model)]
    res = {"census": census.remote(model)}  # also caches SOB data on the volume before the SOB jobs start
    res["fullsob_rc"] = list(fullsob.starmap([(model, tag, "text"), (model, tag, "image,audio")]))
    vol.reload()
    _sh(f"cd {ROOT} && python eval/sob_eval.py score --run /vol/eval/fullsob_{tag}")
    s = json.loads(Path(f"/vol/eval/fullsob_{tag}/score.json").read_text())
    res["fullsob"] = {"overall": round(s["overall_raw"], 4), "per_modality": s["per_modality"]}
    res["latency_h100"], res["latency_l40s"] = [c.get() for c in lat]
    Path(f"/vol/eval/final_{tag}.json").write_text(json.dumps(res, indent=1))
    vol.commit()
    print("DRIVER_RESULT", json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    import sys
    fn = sys.argv[1] if len(sys.argv) > 1 else "driver"
    print("spawned", modal.Function.from_name(APP, fn).spawn().object_id)
