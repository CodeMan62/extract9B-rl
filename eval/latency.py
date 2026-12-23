"""E2E latency + output sanity, mimicking the challenge eval: vLLM OpenAI server, standard chat completions,
JSON response format, sequential requests, NO chat_template_kwargs (so the model's DEFAULT template behaviour applies).

  python eval/latency.py --model PATH --gpu 2 [--n 40] [--port 8011] [--response-format json_object|json_schema|none]
Prints: mean/median/p90 E2E seconds, fraction of responses that parse as JSON, fraction containing <think>.
"""
import argparse, json, os, shutil, statistics, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "sob"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu", default="2")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--response-format", default="json_object")
    ap.add_argument("--max-model-len", type=int, default=65536)
    a = ap.parse_args()
    from datasets import load_dataset, concatenate_datasets
    from sob.common.prompts import SYSTEM_PROMPT
    recs = []
    for cfg in ("default", "image", "audio"):
        dd = load_dataset("interfaze-ai/system-one-extraction", cfg)
        recs += [dict(r, _mod={"default": "text"}.get(cfg, cfg)) for r in concatenate_datasets(list(dd.values()))]
    recs = recs[:: max(1, len(recs) // a.n)][: a.n]
    (ROOT / "logs").mkdir(exist_ok=True)
    log = open(ROOT / "logs" / f"latency_server_{a.port}.log", "w")
    vllm_bin = ROOT / ".venv-vllm/bin/vllm"
    vllm_bin = str(vllm_bin) if vllm_bin.exists() else shutil.which("vllm")
    srv = subprocess.Popen([vllm_bin, "serve", a.model, "--port", str(a.port),
                            "--max-model-len", str(a.max_model_len), "--served-model-name", "m"],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu), stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen(f"http://localhost:{a.port}/v1/models", timeout=2); break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None:
                    raise SystemExit("vllm server exited; see " + log.name)
                time.sleep(5)
        times, ok, think, outs, by_mod = [], 0, 0, [], {}
        for idx, r in enumerate([recs[0]] + recs):  # first request = warm-up, not timed
            schema = json.loads(r["json_schema"]) if isinstance(r["json_schema"], str) else r["json_schema"]
            body = {"model": "m", "temperature": 0, "max_tokens": 2048, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context:\n{r['context']}\n\nQuestion: {r['question']}\n\n"
                                            f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}"}]}
            if a.response_format == "json_object":
                body["response_format"] = {"type": "json_object"}
            elif a.response_format == "json_schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
            req = urllib.request.Request(f"http://localhost:{a.port}/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            t = time.time()
            resp = json.loads(urllib.request.urlopen(req, timeout=600).read())
            dt = time.time() - t
            if idx == 0:
                continue
            times.append(dt)
            by_mod.setdefault(r["_mod"], []).append(dt)
            msg = resp["choices"][0]["message"]
            txt = (msg.get("content") or "")
            think += ("<think>" in txt) or bool(msg.get("reasoning_content") or msg.get("reasoning"))
            try:
                json.loads(txt.strip()); ok += 1
            except Exception:  # noqa: BLE001
                outs.append(txt[:200])
        res = {"model": a.model, "rf": a.response_format, "n": len(times), "mean_s": round(statistics.mean(times), 2),
               "median_s": round(statistics.median(times), 2), "p90_s": round(sorted(times)[int(.9 * len(times)) - 1], 2),
               "json_ok": ok / len(times), "thinking": think / len(times),
               "speed_points": round(max(0, 1 - statistics.mean(times) / 30) * 100, 1),
               "per_modality": {m: {"n": len(v), "mean_s": round(statistics.mean(v), 2)} for m, v in by_mod.items()},
               "bad_examples": outs[:3]}
        print(json.dumps(res, indent=2))
    finally:
        srv.terminate()
        srv.wait(timeout=60)


if __name__ == "__main__":
    main()
