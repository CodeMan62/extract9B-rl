"""Upload the final model (Modal volume ig-9b /final/exp391_tpl4) + model card + base LICENSE to a private HF repo, in one commit.

  modal run modal_app/hf_upload.py --repo CodeMan62/interfaze-extract-9b
"""
from pathlib import Path

import modal

app = modal.App("ig-hf-upload")
vol = modal.Volume.from_name("ig-9b")
HERE = Path(__file__).resolve().parents[1]
img = (modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub>=1.0", "hf_xet")
       .add_local_file(HERE / "release/README.md", "/root/README.md"))


@app.function(image=img, volumes={"/vol": vol}, secrets=[modal.Secret.from_name("huggingface")],
              cpu=8, memory=16384, timeout=90 * 60)
def upload(repo: str, private: bool = True):
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi()
    src = Path("/vol/final/exp391_tpl4")
    ops = [CommitOperationAdd(path_in_repo=f.name, path_or_fileobj=str(f)) for f in sorted(src.iterdir()) if f.is_file()]
    ops += [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj="/root/README.md"),
            CommitOperationAdd(path_in_repo="LICENSE", path_or_fileobj="/vol/base/Qwen3.5-9B/LICENSE")]
    print("files:", [(o.path_in_repo) for o in ops], flush=True)
    url = api.create_repo(repo, private=private, repo_type="model", exist_ok=True)
    info = api.create_commit(repo, operations=ops, commit_message="exp391 + reference-calculation chat template v4")
    files = {s.rfilename: s.size for s in api.model_info(repo, files_metadata=True).siblings}
    return {"repo": str(url), "commit": info.oid, "private": api.model_info(repo).private, "files": files}


@app.local_entrypoint()
def main(repo: str, public: bool = False):
    import json
    print("UPLOAD_RESULT", json.dumps(upload.remote(repo, not public), indent=1))
