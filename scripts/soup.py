"""Uniform weight average of merged models that share one base (model soup). CPU only."""
import argparse, json, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--weights", nargs="*", type=float)
ap.add_argument("--out", required=True)
a = ap.parse_args()
w = a.weights or [1.0 / len(a.models)] * len(a.models)
assert len(w) == len(a.models) and abs(sum(w) - 1) < 1e-6
src = [Path(m) for m in a.models]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
shards = sorted(p.name for p in src[0].glob("*.safetensors"))
for m in src[1:]:
    assert sorted(p.name for p in m.glob("*.safetensors")) == shards, f"shard mismatch {m}"
for sh in shards:
    acc = None
    for m, wi in zip(src, w):
        t = load_file(str(m / sh))
        if acc is None:
            acc = {k: v.float() * wi for k, v in t.items()}
            dtypes = {k: v.dtype for k, v in t.items()}
        else:
            assert t.keys() == acc.keys()
            for k, v in t.items(): acc[k] += v.float() * wi
        del t
    save_file({k: v.to(dtypes[k]).contiguous() for k, v in acc.items()}, str(out / sh), metadata={"format": "pt"})
    print("wrote", sh, flush=True)
for f in src[0].iterdir():
    if not f.name.endswith(".safetensors") and f.is_file():
        shutil.copy(f, out / f.name)
print("done", out)
