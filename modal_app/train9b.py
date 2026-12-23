"""Final 9B run on Modal (budget ~$25): Qwen3.5-9B LoRA SFT on 8xH100 -> merge + text-only (CPU) -> score (1xH100).

  modal run modal_app/train9b.py::stage            # upload data + dev sets, pre-download base, pre-tokenize (CPU)
  modal deploy modal_app/train9b.py && python modal_app/train9b.py   # spawn pipeline (laptop-independent)
"""
import os
import subprocess
from pathlib import Path

import modal

APP = "ig-9b"
app = modal.App(APP)
vol = modal.Volume.from_name("ig-9b", create_if_missing=True)
HERE = Path(__file__).resolve().parents[1]
BASE = "Qwen/Qwen3.5-9B"

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    # exact copy of the L40 box's working train env (pip resolution of the pins alone fails)
    .add_local_file(HERE / "modal_stage/m9/train_freeze.txt", "/tmp/train_freeze.txt", copy=True)
    .run_commands("pip install uv",
                  "uv pip install --system --no-deps -r /tmp/train_freeze.txt",
                  "uv pip install --system --no-deps 'axolotl-cut-cross-entropy @ git+https://github.com/axolotl-ai-cloud/ml-cross-entropy.git@dbb0713aaea64b4f3cd38ecaaed08c1672758443'",
                  "uv pip install --system hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf", "AXOLOTL_DO_NOT_TRACK": "1"})
    .add_local_file(HERE / "scripts/to_text_only.py", "/root/ig/scripts/to_text_only.py")
    .add_local_file(HERE / "scripts/merge_adapter.py", "/root/ig/scripts/merge_adapter.py")
    .add_local_file(HERE / "scripts/soup.py", "/root/ig/scripts/soup.py")
)
eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("vllm==0.35.0", "datasets", "pandas", "jsonschema", "pydantic", "python-dotenv", "pyarrow", "tqdm",
                    "huggingface_hub[hf_transfer]", "pyyaml")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/vol/hf"})
    .add_local_dir(HERE / "third_party/sob", "/root/ig/third_party/sob", ignore=["data/**", ".git/**", "**/*.png", "**/*.pdf"])
    .add_local_dir(HERE / "eval", "/root/ig/eval")
    .add_local_dir(HERE / "common", "/root/ig/common")
)

TRAIN_CFG = {
    "base_model": "/vol/base/Qwen3.5-9B",
    "plugins": ["axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin"],
    "strict": False,
    "datasets": [{"path": "/vol/data/exp391.jsonl", "ds_type": "json", "type": "input_output"}],
    "train_on_inputs": False, "val_set_size": 0.0,
    "output_dir": "/vol/out/exp391", "dataset_prepared_path": "/vol/prepared/exp391",
    "sequence_len": 22528, "sample_packing": False, "pad_to_sequence_len": False,
    "adapter": "lora", "lora_r": 64, "lora_alpha": 128, "lora_dropout": 0.0,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                            "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"],
    "gradient_accumulation_steps": 2, "micro_batch_size": 1, "num_epochs": 1,
    "optimizer": "adamw_torch_fused", "lr_scheduler": "cosine", "learning_rate": 1e-4, "warmup_ratio": 0.05,
    "weight_decay": 0.0, "bf16": True, "tf32": True, "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False}, "attn_implementation": "sdpa", "sdpa_varlen": True,
    "logging_steps": 5, "save_strategy": "no", "seed": 42, "dataloader_num_workers": 4,
    "max_steps": 250,  # ~4000 rows: 8xH100 runs ~7 s/step (no packing -> slowest rank per step); fits ~30 min / $25 budget
}


# exp392: continue exp391's adapter on a fresh 3400-row sample (computed-figure-heavy), lower LR
CFG392 = dict(TRAIN_CFG, datasets=[{"path": "/vol/data/exp392.jsonl", "ds_type": "json", "type": "input_output"}],
              output_dir="/vol/out/exp392", dataset_prepared_path="/vol/prepared/exp392", lora_model_dir="/vol/out/exp391",
              learning_rate=5e-5, warmup_ratio=0.03, max_steps=200)


def _write_cfg(cfg=None, name="exp391"):
    import yaml
    p = Path(f"/root/{name}.yaml")
    p.write_text(yaml.safe_dump(cfg or TRAIN_CFG))
    return p


def _stream(cmd, env=None, keys=("loss", "Error", "error", "it/s", "s/it", "Traceback", "Saving", "saved")):
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, shell=isinstance(cmd, str))
    last = ""
    for line in p.stdout:
        for part in line.replace("\r", "\n").split("\n"):
            if any(k in part for k in keys) and part[:60] != last[:60]:
                print(part[:300], flush=True)
                last = part
    return p.wait()


@app.function(image=train_image, volumes={"/vol": vol}, cpu=16, memory=65536, timeout=45 * 60)
def prep():
    """CPU only: base model -> volume, gunzip data, axolotl preprocess (tokenize) so GPU time is training only."""
    import gzip, shutil
    from huggingface_hub import snapshot_download
    snapshot_download(BASE, local_dir="/vol/base/Qwen3.5-9B")
    with gzip.open("/vol/data/exp391.jsonl.gz", "rb") as fi, open("/vol/data/exp391.jsonl", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    rc = _stream(f"axolotl preprocess {_write_cfg()}")
    vol.commit()
    print("prep rc", rc)
    return rc


@app.function(image=train_image, volumes={"/vol": vol}, gpu="H100:8", cpu=32, memory=262144, timeout=50 * 60)
def train():
    # each torchrun rank refreshes sigstore's TUF cache at startup; 8 ranks sharing one cache dir race on
    # root_history symlinks (FileExistsError). Give every rank its own XDG data dir via sitecustomize.
    import site
    Path(site.getsitepackages()[0], "sitecustomize.py").write_text(
        "import os\nr = os.environ.get('LOCAL_RANK')\nif r is not None:\n    os.environ['XDG_DATA_HOME'] = f'/tmp/xdg_rank{r}'\n")
    rc = _stream(f"axolotl train {_write_cfg()}")
    vol.commit()
    print("train rc", rc, "adapter:", sorted(os.listdir("/vol/out/exp391")) if os.path.exists("/vol/out/exp391") else None)
    return rc


@app.function(image=train_image, volumes={"/vol": vol}, cpu=16, memory=98304, timeout=40 * 60)
def merge():
    rc = _stream("python /root/ig/scripts/merge_adapter.py --base /vol/base/Qwen3.5-9B --adapter /vol/out/exp391 --out /vol/final/exp391_vlm",
                 keys=("merged", "Error", "Traceback"))
    rc = rc or _stream("python /root/ig/scripts/to_text_only.py --src /vol/final/exp391_vlm --dst /vol/final/exp391_text",
                       keys=("params", "Error", "Traceback"))
    vol.commit()
    return rc


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="H100", cpu=8, memory=65536, timeout=40 * 60)
def evaluate(model: str = "/vol/final/exp391_text", tag: str = "exp391"):
    vol.reload()  # see files staged after the container started
    root = Path("/root/ig")
    py = f"python {root}/eval/sob_eval.py"
    run, dev = f"/vol/eval/{tag}", "/vol/dev"
    jobs = [f"infer --model {model} --run {run}_practice --modality {m} --source practice --max-model-len 65536" for m in ("text", "image", "audio")]
    jobs += [f"infer --model {model} --run {run}_dev --modality text --source jsonl --path {dev}/email_dev.jsonl --max-model-len 65536",
             f"infer --model {model} --run {run}_dev --modality image --source jsonl --path {dev}/inv_dev.jsonl,{dev}/stmt_dev.jsonl --max-model-len 65536",
             f"infer --model {model} --run {run}_dev --modality audio --source jsonl --path {dev}/call_dev.jsonl,{dev}/meeting_dev50.jsonl --max-model-len 65536"]
    for j in jobs:
        _stream(f"cd {root} && {py} {j}", keys=("Error", "Traceback", "Wrote"))
    import json
    out = {}
    for r in (f"{run}_practice", f"{run}_dev"):
        _stream(f"cd {root} && {py} score --run {r} --weighting count", keys=("score",))
        s = json.loads(Path(r, "score.json").read_text())
        out[r] = {"overall": round(s["overall_raw"], 4), "val_acc": {m: round(d["val_acc"], 3) for m, d in s["per_modality"].items()},
                  "json_pass": {m: round(d["json_pass"], 3) for m, d in s["per_modality"].items()}}
    vol.commit()
    print(json.dumps(out, indent=1))
    return out


@app.function(image=train_image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=150 * 60)
def pipeline():
    """Runs on Modal (survives the laptop): train -> merge -> evaluate."""
    if train.remote() != 0:
        return "train failed"
    if merge.remote() != 0:
        return "merge failed"
    return evaluate.remote()


@app.local_entrypoint()
def stage():
    stage_dir = HERE / "modal_stage/m9"
    with vol.batch_upload(force=True) as b:
        b.put_file(str(stage_dir / "exp391_data.jsonl.gz"), "/data/exp391.jsonl.gz")
        b.put_directory(str(stage_dir / "dev"), "/dev")
    print("uploaded; prep rc", prep.remote())


if __name__ == "__main__":
    import sys
    f = modal.Function.from_name(APP, sys.argv[1] if len(sys.argv) > 1 else "pipeline")
    print("spawned", f.spawn().object_id)


@app.function(image=train_image, volumes={"/vol": vol}, cpu=16, memory=65536, timeout=30 * 60)
def prep392():
    import gzip, shutil
    with gzip.open("/vol/data/exp392.jsonl.gz", "rb") as fi, open("/vol/data/exp392.jsonl", "wb") as fo:
        shutil.copyfileobj(fi, fo)
    rc = _stream(f"axolotl preprocess {_write_cfg(CFG392, 'exp392')}")
    vol.commit()
    return rc


@app.function(image=train_image, volumes={"/vol": vol}, gpu="H100:8", cpu=32, memory=262144, timeout=40 * 60)
def train392():
    import site
    Path(site.getsitepackages()[0], "sitecustomize.py").write_text(
        "import os\nr = os.environ.get('LOCAL_RANK')\nif r is not None:\n    os.environ['XDG_DATA_HOME'] = f'/tmp/xdg_rank{r}'\n")
    rc = _stream(f"axolotl train {_write_cfg(CFG392, 'exp392')}")
    vol.commit()
    print("train392 rc", rc, sorted(os.listdir("/vol/out/exp392")) if os.path.exists("/vol/out/exp392") else None)
    return rc


@app.function(image=train_image, volumes={"/vol": vol}, cpu=16, memory=98304, timeout=40 * 60)
def post392():
    rc = _stream("python /root/ig/scripts/merge_adapter.py --base /vol/base/Qwen3.5-9B --adapter /vol/out/exp392 --out /vol/final/exp392_vlm",
                 keys=("merged", "Error", "Traceback"))
    rc = rc or _stream("python /root/ig/scripts/to_text_only.py --src /vol/final/exp392_vlm --dst /vol/final/exp392_text",
                       keys=("params", "Error", "Traceback"))
    rc = rc or _stream("python /root/ig/scripts/soup.py --models /vol/final/exp391_text /vol/final/exp392_text --out /vol/final/soup_391_392_text",
                       keys=("done", "Error", "Traceback"))
    vol.commit()
    return rc


@app.function(image=train_image, volumes={"/vol": vol}, cpu=2, memory=4096, timeout=150 * 60)
def pipeline392():
    """prep (CPU) -> train (8xH100) -> merge+text-only+soup (CPU) -> eval exp392 and soup in parallel (1xH100 each)."""
    if prep392.remote() != 0:
        return "prep failed"
    if train392.remote() != 0:
        return "train failed"
    if post392.remote() != 0:
        return "post failed"
    res = list(evaluate.starmap([("/vol/final/exp392_text", "exp392"), ("/vol/final/soup_391_392_text", "soup391_392")]))
    print("PIPELINE392", res)
    return res


@app.local_entrypoint()
def stage392():
    with vol.batch_upload(force=True) as b:
        b.put_file(str(HERE / "modal_stage/m9/exp392_data.jsonl.gz"), "/data/exp392.jsonl.gz")
    print("uploaded exp392 data")
