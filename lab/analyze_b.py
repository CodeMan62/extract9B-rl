"""Error analysis of SOB responses (eval-only; never used for training data)."""
import json, sys, re, collections
from jsonschema import Draft7Validator

PUNCT = re.compile(r"[^\w\s]")


def flat(v, p=""):
    out = {}
    if isinstance(v, dict):
        for k, c in v.items():
            out.update(flat(c, f"{p}.{k}" if p else k))
        return out
    if isinstance(v, list):
        for i, c in enumerate(v):
            out.update(flat(c, f"{p}[{i}]"))
        return out
    if p:
        out[p] = v
    return out


def f1(a, b):
    if a + b == 0:
        return 0
    return 2 * a * b / (a + b)


def norm(x):
    return " ".join(PUNCT.sub(" ", str(x).lower()).split())


def leafcat(g, p):
    if g is None and p is not None:
        return "gt_null_pred_value"
    if p is None and g is not None:
        return "gt_value_pred_null"
    if isinstance(g, bool) or isinstance(p, bool):
        return "bool_wrong"
    if type(g) != type(p) and not (isinstance(g, (int, float)) and isinstance(p, (int, float))):
        if str(g).strip() == str(p).strip():
            return "type_mismatch_same_text"
        return f"type_diff_{type(g).__name__}_vs_{type(p).__name__}"
    if isinstance(g, (int, float)):
        return "number_wrong"
    gs, ps = str(g), str(p)
    if gs.lower() == ps.lower():
        return "case_only"
    if norm(gs) == norm(ps):
        return "punct_ws_only"
    if norm(gs) and norm(gs) in norm(ps):
        return "pred_superset(verbose)"
    if norm(ps) and norm(ps) in norm(gs):
        return "pred_subset(truncated)"
    if re.search(r"\d{4}", gs) and re.search(r"\d", ps) and any(m in gs.lower() + ps.lower() for m in
            ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "-", "/"]):
        return "date_or_numfmt"
    gt_t, pr_t = set(norm(gs).split()), set(norm(ps).split())
    if gt_t & pr_t:
        return "partial_overlap"
    return "wrong_value"


def main(resp, recs, label):
    rows = {json.loads(l)["record_id"]: json.loads(l) for l in open(recs)}
    C = collections.Counter()  # record-level failure (weighted)
    L = collections.Counter()  # leaf level mismatch categories
    S = collections.Counter()  # schema error validators
    G = collections.Counter()  # coverage gate failure subtypes
    tot_w = 0
    ex = collections.defaultdict(list)
    for l in open(resp):
        r = json.loads(l)
        rid = r["metadata"]["record_id"]
        m = rows[rid]
        w = m["difficulty_weight"]
        tot_w += w
        cand, gt = r["output"]["candidate_response"], r["output"]["ground_truth"]
        schema = r["input"]["json_schema"]
        if isinstance(schema, str):
            schema = json.loads(schema)
        if not isinstance(cand, (dict, list)):
            C["unparsed"] += w
            ex["unparsed"].append(str(cand)[:300])
            continue
        if not m["schema_compliance"]:
            C["schema_violation"] += w
            errs = list(Draft7Validator(schema).iter_errors(cand))
            kinds = set()
            for e in errs:
                k = e.validator
                if k == "type":
                    k = f"type(expected {e.validator_value}, got {type(e.instance).__name__})"
                kinds.add(k)
            for k in kinds:
                S[k] += w
            ex["schema_violation"].append((r["input"]["question"][:120], [e.message[:150] for e in errs[:3]]))
            continue
        gl, pl = flat(gt), flat(cand)
        inter = len(set(gl) & set(pl))
        psf = f1(inter / len(pl) if pl else 0, inter / len(gl) if gl else 0)
        if psf < 0.95:
            C["coverage_gate(path_f1<0.95)"] += w
            miss = set(gl) - set(pl)
            extra = set(pl) - set(gl)
            # list length mismatch?
            idx = lambda s: {re.sub(r"\[\d+\]", "[]", x) for x in s}
            sub = []
            if any("[" in x for x in miss | extra):
                lm = [x for x in miss if "[" in x]
                le = [x for x in extra if "[" in x]
                if lm and not le:
                    sub.append("list_too_short")
                elif le and not lm:
                    sub.append("list_too_long")
                elif lm and le:
                    sub.append("list_both")
            nm = [x for x in miss if "[" not in x]
            ne = [x for x in extra if "[" not in x]
            if nm:
                sub.append("missing_keys")
            if ne:
                sub.append("extra_keys")
            G["+".join(sub) or "other"] += w
            ex["gate"].append((r["input"]["question"][:120], sorted(miss)[:4], sorted(extra)[:4]))
            continue
        bad = [(k, gl[k], pl.get(k)) for k in gl if k in pl and gl[k] != pl[k]]
        if bad:
            C["value_mismatch"] += w
        else:
            if m["strict_json_em"]:
                C["perfect"] += w
            else:
                C["ok_but_not_strict(extra keys)"] += w
        for k, g, p in bad:
            c = leafcat(g, p)
            L[c] += w / len(gl)
            if len(ex[c]) < 400:
                ex[c].append((k, g, p))
    print(f"==== {label}  total weight {tot_w}")
    print("-- record outcome (weighted share):")
    for k, v in C.most_common():
        print(f"  {k:40s} {v / tot_w:.4f}")
    print("-- schema violation validators (weighted share of records):")
    for k, v in S.most_common(15):
        print(f"  {k:60s} {v / tot_w:.4f}")
    print("-- coverage gate subtypes:")
    for k, v in G.most_common():
        print(f"  {k:40s} {v / tot_w:.4f}")
    print("-- leaf mismatch categories (val_acc points lost, weighted):")
    for k, v in L.most_common():
        print(f"  {k:40s} {v / tot_w:.4f}")
    json.dump(ex, open(f"/tmp/ex_{label}.json", "w"), default=str, ensure_ascii=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
