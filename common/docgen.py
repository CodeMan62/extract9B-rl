"""Shared core for challenge-style synthetic extraction data (emails / GST invoices / bank statements / calls).

A generator builds a list of Field(path, type, desc, value) with EXACT values (computed in code), then calls
make_record(...) which:
  - picks a key-naming style (snake / camel / flat-prefixed) and a group name for computed fields
    (analysis / computed_figures / computedFigures / flat "computed_figures_x" / "analysisX"),
  - makes every leaf nullable: {"type": [t, "null"], "description": desc + " Use null if the document does not state it."},
  - builds the nested schema + ground truth,
  - picks a question phrasing and a prompt template, and returns a pool row (same format as common.prompting.pool_record).

Conventions copied from the practice set (interfaze-ai/system-one-extraction):
  * dates in GT are ISO YYYY-MM-DD when the description says so; descriptions carry the format rule
  * numbers are JSON numbers (no commas / currency); integers for counts
  * a field whose fact is absent from the document has value None (include ~1-3 such fields per record)
"""
import json
import random
import re
from dataclasses import dataclass
from typing import Any

from common.prompting import SYSTEM_PROMPT, user_message

NULL_SUFFIX = " Use null if the document does not state it."


@dataclass
class Field:
    path: tuple            # e.g. ("po_number",) or ("computed", "total_units") — "computed" = the analysis group
    type: str              # "string" | "number" | "integer" | "boolean"
    desc: str
    value: Any             # exact GT value (None if the document does not state it)


def camel(s):
    p = s.split("_")
    return p[0] + "".join(x[:1].upper() + x[1:] for x in p[1:])


GROUPS = ["analysis", "computed_figures", "computedFigures"]


def _key(part, style):
    return camel(part) if style == "camel" else part


def make_schema_and_gt(fields, rng, style=None, group_mode=None):
    style = style or rng.choice(["snake", "snake", "camel"])
    group_mode = group_mode or rng.choice(["nested", "nested", "flat_prefix"])
    gname = rng.choice(GROUPS) if style == "snake" else rng.choice(["analysis", "computedFigures"])
    if style == "camel" and gname == "computed_figures":
        gname = "computedFigures"
    schema = {"type": "object", "properties": {}}
    gt = {}

    def put(container_s, container_g, key, f):
        container_s["properties"][key] = {"type": [f.type, "null"], "description": f.desc + NULL_SUFFIX}
        container_g[key] = f.value

    for f in fields:
        parts = list(f.path)
        if parts[0] == "computed":
            leaf = parts[-1]
            if group_mode == "flat_prefix":
                key = (f"{gname}_{leaf}" if style == "snake" else gname + leaf[:1].upper() + camel(leaf)[1:])
                put(schema, gt, _key(key, "snake") if style == "snake" else key, f)
                continue
            parts = [gname] + parts[1:]
        cs, cg = schema, gt
        for p in parts[:-1]:
            k = p if p in GROUPS else _key(p, style)
            if k not in cs["properties"]:
                cs["properties"][k] = {"type": "object", "properties": {}}
                cg[k] = {}
            cs, cg = cs["properties"][k], cg[k]
        put(cs, cg, _key(parts[-1], style), f)
    return schema, gt


PROMPT_VARIANTS = [
    None,  # SOB/vLLM prompt (common.prompting) — most of the time
    ("You are a precise information extraction system. Read the document and return a JSON object that matches the "
     "provided JSON schema exactly. Output only JSON.",
     "Document:\n{context}\n\nTask: {question}\n\nJSON schema:\n{schema}"),
    ("Extract structured data from the user's document. Respond with a single valid JSON object conforming to the schema. "
     "Use null for any field the document does not state. Compute derived figures exactly.",
     "{question}\n\nSchema:\n{schema}\n\n---\n{context}"),
    (None, "Extract the following information as JSON.\n\nSchema: {schema_compact}\n\nText:\n{context}\n\n{question}"),
]


def make_record(rid, context, question, fields, tags, rng, prompt_mix=0.3):
    schema, gt = make_schema_and_gt(fields, rng)
    if rng.random() >= prompt_mix:
        system, user = SYSTEM_PROMPT, user_message(context, question, schema)
    else:
        sysp, tmpl = rng.choice(PROMPT_VARIANTS[1:])
        system = sysp or SYSTEM_PROMPT
        user = tmpl.format(context=context, question=question, schema=json.dumps(schema, indent=2),
                           schema_compact=json.dumps(schema))
    row = {"id": rid, "system": system, "user": user, "answer": json.dumps(gt, ensure_ascii=False), "tags": tags,
           "context": context, "question": question, "json_schema": schema, "ground_truth": gt}
    return row


# ---------- formatting helpers (vary surface forms; GT stays canonical) ----------
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def fmt_date(d, rng, style=None):
    style = style or rng.choice(["long", "long", "dmy_slash", "dmy_dash_mon", "iso", "mon_d_y"])
    if style == "long":
        return f"{d.day:02d} {MONTHS[d.month - 1]} {d.year}" if rng.random() < .5 else f"{d.day} {MONTHS[d.month - 1]} {d.year}"
    if style == "dmy_slash":
        return f"{d.day:02d}/{d.month:02d}/{d.year}"
    if style == "dmy_dash_mon":
        return f"{d.day:02d}-{MONTHS[d.month - 1][:3]}-{d.year}"
    if style == "iso":
        return d.isoformat()
    return f"{MONTHS[d.month - 1][:3]} {d.day}, {d.year}"


def inr(x, rng=None, style=None):
    """Indian-style grouping 12,34,567.89 or western 1,234,567.89 or plain."""
    rng = rng or random
    style = style or rng.choice(["indian", "indian", "western", "plain"])
    neg = x < 0
    x = abs(round(x, 2))
    whole, frac = f"{x:.2f}".split(".")
    if style == "plain":
        s = f"{whole}.{frac}"
    elif style == "western":
        s = f"{int(whole):,}.{frac}"
    else:
        if len(whole) > 3:
            head, tail = whole[:-3], whole[-3:]
            head = re.sub(r"(\d)(?=(\d\d)+$)", r"\1,", head)
            s = f"{head},{tail}.{frac}"
        else:
            s = f"{whole}.{frac}"
    return ("-" if neg else "") + s


def r2(x):
    return round(x + 0.0, 2)
