"""Prompt format shared by training data and eval. MUST stay identical to
third_party/sob/sob/providers/vllm.py (SOB's official vLLM inference prompt)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party" / "sob"))
from sob.common.prompts import SYSTEM_PROMPT  # noqa: E402


def parse_if_string(x):
    return json.loads(x) if isinstance(x, str) else x


def user_message(context: str, question: str, schema) -> str:
    schema_str = json.dumps(parse_if_string(schema), indent=2)
    return (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Respond with JSON matching this schema:\n{schema_str}\n\n"
        f"Return ONLY the JSON object.\n\n"
    )


def pool_record(rid, context, question, schema, answer, tags):
    """Canonical pool row. answer = python object (the target JSON)."""
    return {"id": rid, "system": SYSTEM_PROMPT, "user": user_message(context, question, schema),
            "answer": json.dumps(parse_if_string(answer), ensure_ascii=False), "tags": tags}


def render_segments(tok, row):
    """Axolotl `input_output` segments: prompt (unlabeled) + JSON answer (labeled)."""
    msgs = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return {"segments": [{"text": prompt, "label": False},
                         {"text": row["answer"] + "<|im_end|>", "label": True},
                         {"text": "\n", "label": False}]}
