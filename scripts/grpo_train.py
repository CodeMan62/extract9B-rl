"""GRPO (Dr.GRPO loss, no KL) on top of a merged SFT model, reward = exact field-level match vs programmatic labels.

  python scripts/grpo_train.py --exp lab/exps/exp351.yaml --out runs/exp351_ch/out
exp.grpo keys: base_model, mix {src: w}, n_prompts, max_prompt_tokens, num_generations, batch (completions/step),
               max_completion, lr, steps, temperature, lora_r, loss_type, beta, max_min (wall-clock cap)
Writes <out>/merged (LoRA merged into the SFT weights) + tokenizer.
"""
import argparse, json, random, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from dpo_build import score  # same field-level scorer as DPO pair building  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch, yaml
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    g = yaml.safe_load(open(a.exp))["grpo"]
    base = g["base_model"] if Path(g["base_model"]).is_absolute() else str(ROOT / g["base_model"])
    server = None
    if g.get("vllm_server"):  # rollouts from a TRL vLLM server on the 2nd visible GPU; trainer on the 1st
        import os, subprocess, urllib.request
        sg = os.environ["GRPO_SERVER_GPU"]  # set by run.py: trainer sees only GPU a, server runs on GPU b
        port = g.get("vllm_port", 8100 + int(sg))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=sg)
        server = subprocess.Popen([os.environ.get("TRL_BIN", str(ROOT / ".venv-vllm/bin/trl")), "vllm-serve", "--model", base, "--port", str(port),
                                   "--gpu_memory_utilization", "0.85", "--max_model_len", str(g.get("max_prompt_tokens", 4096) + g.get("max_completion", 768) + 64),
                                   "--enable_prefix_caching", "True"], env=env, stdout=open(Path(a.out).parent / "vllm_server.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health/", timeout=2); break
            except Exception:
                time.sleep(5)
        else:
            server.kill(); raise RuntimeError("vllm server did not come up")
        g["_port"] = port
    tok = AutoTokenizer.from_pretrained(base)
    rng = random.Random(g.get("seed", 0))
    tot = sum(g["mix"].values())
    rows = []
    for src, w in g["mix"].items():
        pool = [json.loads(l) for l in open(ROOT / "data" / "pool" / f"{src}.jsonl")]
        rng.shuffle(pool)
        take = []
        for r in pool:
            if len(take) >= round(g["n_prompts"] * w / tot):
                break
            msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if len(tok(p).input_ids) <= g.get("max_prompt_tokens", 4096):
                g0 = r.get("ground_truth", r.get("answer"))  # teacher pools store the label as "answer"
                gt = g0 if isinstance(g0, (dict, list)) else json.loads(g0)
                take.append({"prompt": p, "gt": json.dumps(gt, ensure_ascii=False)})
        rows += take
    rng.shuffle(rows)
    print(f"grpo prompts: {len(rows)}", flush=True)
    ds = Dataset.from_list(rows)

    stats = {"n": 0, "sum": 0.0}

    def field_reward(completions, gt, **kw):
        out = []
        for c, t in zip(completions, gt):
            text = c if isinstance(c, str) else c[0]["content"]
            s = score(text.strip(), json.loads(t))
            out.append(s)
            stats["n"] += 1
            stats["sum"] += s
        return out

    class TimeCap(TrainerCallback):
        def __init__(self, minutes):
            self.t0, self.cap = time.time(), minutes * 60

        def on_step_end(self, args, state, control, **kw):
            if time.time() - self.t0 > self.cap:
                print(f"time cap hit at step {state.global_step}", flush=True)
                control.should_training_stop = True
            if state.global_step % 5 == 0 and stats["n"]:
                print(f"step {state.global_step} mean_reward {stats['sum'] / stats['n']:.4f}", flush=True)
                stats["n"], stats["sum"] = 0, 0.0

    model = AutoModelForImageTextToText.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")  # keep Qwen3_5ForConditionalGeneration layout so vLLM/eval load it unchanged
    cfg = GRPOConfig(
        output_dir=a.out, learning_rate=g.get("lr", 2e-5), lr_scheduler_type="constant_with_warmup", warmup_steps=3,
        per_device_train_batch_size=g.get("micro_batch", 8), gradient_accumulation_steps=g.get("batch", 16) // g.get("micro_batch", 8),
        num_generations=g.get("num_generations", 8), max_completion_length=g.get("max_completion", 768),
        temperature=g.get("temperature", 0.9), top_p=1.0, beta=g.get("beta", 0.0), loss_type=g.get("loss_type", "dr_grpo"),
        scale_rewards=g.get("scale_rewards", "group"), mask_truncated_completions=True,
        max_steps=g.get("steps", 80), logging_steps=1, save_strategy="no", report_to=[], bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, seed=g.get("seed", 0),
        use_vllm=bool(server), **({"vllm_mode": "server", "vllm_server_host": "127.0.0.1", "vllm_server_port": g["_port"],
                                   "vllm_group_port": g["_port"] + 1000} if server else {}),
    )
    lora = LoraConfig(r=g.get("lora_r", 32), lora_alpha=2 * g.get("lora_r", 32), lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|out_proj)")
    tr = GRPOTrainer(model=model, reward_funcs=[field_reward], args=cfg, train_dataset=ds, processing_class=tok,
                     peft_config=lora, callbacks=[TimeCap(g.get("max_min", 22))])
    try:
        tr.train()
    finally:
        if server:  # kill the whole process group (vLLM EngineCore children outlive the parent otherwise)
            import os, signal
            os.killpg(server.pid, signal.SIGKILL)
    import os
    tr.model.save_pretrained(Path(a.out) / "adapter")  # small LoRA delta (lets a remote box merge it onto the same start model)
    if os.environ.get("GRPO_SKIP_MERGE"):
        print(f"saved adapter {Path(a.out) / 'adapter'}", flush=True)
        return
    merged = tr.model.merge_and_unload()
    md = Path(a.out) / "merged"
    merged.save_pretrained(md, safe_serialization=True)
    tok.save_pretrained(md)
    # keep the SFT model's chat template / generation config files
    for f in ("chat_template.jinja", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        src = Path(base) / f
        if src.exists():
            (md / f).write_bytes(src.read_bytes())
    print(f"saved {md}", flush=True)


if __name__ == "__main__":
    main()
