export PATH=$HOME/.local/bin:$PATH
until [ -x ~/ig/.venv-vllm/bin/hf ]; do sleep 5; done
. ~/ig/.venv-vllm/bin/activate
hf download Qwen/Qwen3.5-4B --local-dir ~/models/Qwen3.5-4B && echo DL_BASE_DONE
hf download sentence-transformers/all-MiniLM-L6-v2 && echo DL_ST_DONE
python - <<PY
from datasets import load_dataset
for n,s in [(None,"test"),(None,"train"),(None,"validation"),("image","train"),("audio","train")]:
    d=load_dataset("interfaze-ai/sob",n,split=s); print("SOB",n,s,len(d))
for n in ["default","image","audio"]:
    try:
        dd=load_dataset("interfaze-ai/system-one-extraction",n); print("PRACTICE",n,{k:len(v) for k,v in dd.items()})
    except Exception as e: print("PRACTICE ERR",n,e)
PY
echo DL_DATA_DONE
hf download Qwen/Qwen3.6-35B-A3B-FP8 --local-dir ~/models/Qwen3.6-35B-A3B-FP8 && echo DL_TEACHER_DONE
