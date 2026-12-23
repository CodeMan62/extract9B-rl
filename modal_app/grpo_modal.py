"""GRPO on Modal H100s (budget-capped). Start model = public Qwen3.5-4B + our LoRA deltas (weighted sum, exact soup).

  modal run modal_app/grpo_modal.py::upload          # once: adapters + pools from modal_stage/ -> volume
  modal run modal_app/grpo_modal.py::build --name soup2 --weights exp361=0.5,exp362=0.5
  modal run --detach modal_app/grpo_modal.py::grpo --name g1 --start soup2 --cfg modal_app/g1.yaml
"""
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("ig-grpo")
vol = modal.Volume.from_name("ig-grpo", create_if_missing=True)
hf = modal.Volume.from_name("ig-hf-cache", create_if_missing=True)
HERE = Path(__file__).resolve().parents[1]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .uv_pip_install("vllm==0.35.0", "trl==1.14.1", "peft==0.21.2", "flash-linear-attention==0.5.2",
                    "accelerate", "datasets", "pyyaml", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/hf"})
    .add_local_file(HERE / "scripts/grpo_train.py", "/root/ig/scripts/grpo_train.py")
    .add_local_file(HERE / "scripts/dpo_build.py", "/root/ig/scripts/dpo_build.py")
)


@app.local_entrypoint()
def upload():
    stage = HERE / "modal_stage"
    with vol.batch_upload(force=True) as b:
        b.put_directory(str(stage / "adapters"), "/adapters")
        b.put_directory(str(stage / "pool"), "/pool")
    print("uploaded")


@app.function(image=image, volumes={"/vol": vol, "/hf": hf}, cpu=8, memory=65536, timeout=1800)
def build_start(name: str, weights: dict):
    """W = W_base + sum_i w_i * (alpha_i/r_i) * B_i @ A_i  (identical to averaging the LoRA-merged models)."""
    import json, shutil, torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    base = Path(snapshot_download("Qwen/Qwen3.5-4B"))
    deltas = {}
    for exp, w in weights.items():
        d = Path("/vol/adapters") / exp
        cfg = json.loads((d / "adapter_config.json").read_text())
        scale = w * cfg["lora_alpha"] / cfg["r"]
        t = load_file(str(d / "adapter_model.safetensors"))
        for k in t:
            if k.endswith("lora_A.weight"):
                mod = k[len("base_model.model."):-len(".lora_A.weight")]
                B = t[k.replace("lora_A", "lora_B")].float()
                deltas[mod + ".weight"] = deltas.get(mod + ".weight", 0) + scale * (B @ t[k].float())
    out = Path("/vol/start") / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    used = 0
    for sh in sorted(base.glob("*.safetensors")):
        t = load_file(str(sh))
        for k in list(t):
            if k in deltas:
                t[k] = (t[k].float() + deltas[k]).to(t[k].dtype).contiguous(); used += 1
        save_file(t, str(out / sh.name), metadata={"format": "pt"})
    assert used == len(deltas), f"applied {used}/{len(deltas)} deltas; key mismatch"
    for f in base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors"):
            shutil.copy(f, out / f.name)
    probe = "model.language_model.layers.0.mlp.down_proj.weight"
    for sh in out.glob("*.safetensors"):
        t = load_file(str(sh))
        if probe in t:
            print("probe", probe, float(t[probe].float().sum()), float(t[probe].float().abs().sum()))
    vol.commit()
    print(f"built {out} with {used} deltas")


@app.local_entrypoint()
def build(name: str, weights: str):
    w = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in weights.split(",")}
    build_start.remote(name, w)


@app.function(image=image, volumes={"/vol": vol, "/hf": hf}, gpu="H100:2", cpu=8, memory=65536, timeout=78 * 60)
def grpo_run(name: str, start: str, cfg_text: str):
    import yaml
    root = Path("/root/ig")
    (root / "data").mkdir(parents=True, exist_ok=True)
    if not (root / "data/pool").exists():
        os.symlink("/vol/pool", root / "data/pool")
    cfg = yaml.safe_load(cfg_text)
    cfg["grpo"]["base_model"] = f"/vol/start/{start}"
    out = Path("/vol/out") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "experiment.yaml").write_text(yaml.safe_dump(cfg))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", GRPO_SERVER_GPU="1", TRL_BIN="trl", GRPO_SKIP_MERGE="1")
    with open(out / "train.log", "w") as log:
        p = subprocess.Popen(["python", str(root / "scripts/grpo_train.py"), "--exp", str(out / "experiment.yaml"),
                              "--out", str(out / "out")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            log.write(line); log.flush()
            if any(s in line for s in ("mean_reward", "grpo prompts", "Error", "error", "time cap", "saved")):
                print(line.rstrip(), flush=True)
        rc = p.wait()
    vol.commit()
    print("rc", rc)
    return rc


@app.local_entrypoint()
def grpo(name: str, start: str, cfg: str):
    print(grpo_run.remote(name, start, Path(cfg).read_text()))


def spawn(name: str, start: str, cfg: str):
    """Laptop-independent: call the DEPLOYED app's function with .spawn() (survives the client going away)."""
    f = modal.Function.from_name("ig-grpo", "grpo_run")
    call = f.spawn(name, start, Path(cfg).read_text())
    print(name, "spawned", call.object_id)


if __name__ == "__main__":  # python-free launcher: `modal shell`-less; run via: uvx --from modal python modal_app/grpo_modal.py g1 soup4 modal_app/g1.yaml
    import sys
    spawn(*sys.argv[1:4])
