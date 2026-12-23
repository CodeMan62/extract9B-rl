"""Merge a PEFT LoRA adapter (e.g. from Modal GRPO) onto a merged start model; keep VLM layout + template files."""
import argparse, shutil
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
m = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16)
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
m.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(a.base).save_pretrained(out)
for f in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
    if (Path(a.base) / f).exists():
        shutil.copy(Path(a.base) / f, out / f)
print("merged ->", out)
