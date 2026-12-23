"""Package a (merged) model for submission: copy weights + patch chat template so thinking is OFF by default.

Qwen3.5's stock template opens '<think>\\n' unless the caller passes enable_thinking=false. The challenge eval calls
plain chat completions (no template kwargs), so we flip the default: thinking only if enable_thinking is explicitly true.

  python scripts/package_model.py --src runs/X/out/merged --dst ~/models/submit_X
"""
import argparse, json, shutil
from pathlib import Path

OLD = """    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- else %}
        {{- '<think>\\n' }}
    {%- endif %}"""
NEW = """    {%- if enable_thinking is defined and enable_thinking is true %}
        {{- '<think>\\n' }}
    {%- else %}
        {{- '<think>\\n\\n</think>\\n\\n' }}
    {%- endif %}"""


def patch(t: str) -> str:
    if OLD not in t:
        raise SystemExit("template pattern not found — inspect chat template manually")
    return t.replace(OLD, NEW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    n = 0
    jt = dst / "chat_template.jinja"
    if jt.exists():
        jt.write_text(patch(jt.read_text())); n += 1
    tc = dst / "tokenizer_config.json"
    if tc.exists():
        c = json.loads(tc.read_text())
        if isinstance(c.get("chat_template"), str):
            c["chat_template"] = patch(c["chat_template"]); tc.write_text(json.dumps(c, indent=2, ensure_ascii=False)); n += 1
    if n == 0:
        raise SystemExit("no chat template found to patch")
    print(f"packaged {dst} (patched {n} template location(s)); thinking OFF by default")


if __name__ == "__main__":
    main()
