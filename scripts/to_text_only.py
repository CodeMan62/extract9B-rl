"""Strip the vision encoder from a Qwen3.5 (Qwen3_5ForConditionalGeneration) checkpoint -> text-only Qwen3_5ForCausalLM.
Needed for the 9B (9.65B with vision, 8.95B text-only) to meet the <=9B limit. Prints the final parameter count."""
import argparse, json, shutil
from pathlib import Path
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "config.json").read_text())
tc = dict(cfg["text_config"])
tc["architectures"] = ["Qwen3_5ForCausalLM"]
tc["model_type"] = tc.get("model_type", "qwen3_5_text")
for k in ("tie_word_embeddings", "torch_dtype", "dtype", "transformers_version"):
    if k in cfg and k not in tc:
        tc[k] = cfg[k]
(dst / "config.json").write_text(json.dumps(tc, indent=2))
total, wmap = 0, {}
for sh in sorted(src.glob("*.safetensors")):
    t = load_file(str(sh))
    out = {}
    for k, v in t.items():
        if k.startswith("model.visual.") or k.startswith("visual."):
            continue
        nk = k.replace("model.language_model.", "model.", 1)
        out[nk] = v.contiguous()
        total += v.numel()
        wmap[nk] = sh.name
    save_file(out, str(dst / sh.name), metadata={"format": "pt"})
(dst / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=1))
for f in src.iterdir():
    if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "model.safetensors.index.json",
                                                                           "preprocessor_config.json", "video_preprocessor_config.json"):
        shutil.copy(f, dst / f.name)
print(f"text-only params: {total:,} ({total/1e9:.3f}B) -> {dst}")
