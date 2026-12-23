"""Latency of exp391 + template v4 on an RTX PRO 6000 (closest to the challenge GPU). Same method as eval/latency.py."""
import json
import os
import subprocess
from pathlib import Path

import modal

APP = "ig-9b-rtx"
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


@app.function(image=eval_image, volumes={"/vol": vol}, gpu="RTX-PRO-6000", cpu=8, memory=65536, timeout=30 * 60)
def latency_rtx6000(model: str = MODEL, n: int = 60):
    vol.reload()
    rc = subprocess.run(f"nvidia-smi --query-gpu=name --format=csv,noheader; cd {ROOT} && python eval/latency.py --model {model} "
                        f"--gpu 0 --n {n} --response-format json_object --max-model-len 65536 > /tmp/lat.json", shell=True).returncode
    txt = Path("/tmp/lat.json").read_text()
    print(txt)
    if rc:
        subprocess.run(f"tail -40 {ROOT}/logs/latency_server_8011.log", shell=True)
        return {"rc": rc, "out": txt[-2000:]}
    return json.loads(txt[txt.index("{"):])
