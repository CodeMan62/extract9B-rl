"""Remote autopilot: keeps GPUs busy with NO LLM in the loop (used while the orchestrator machine is off).

- Adopts in-flight agent runs listed in lab/queue/adopt.json: [{"id": <board id>, "exp": "exp201", "stage": "quick"|"confirm"}]
- Runs queued experiments lab/queue/*.yaml (name order) on idle GPUs. Each yaml may carry
  `autopilot: {sig: "...", hyp: "..."}`; the file is copied to lab/exps/<name>.yaml before running.
- Fixed decision rule: quick delta > MARGIN vs champion quick score -> confirm; confirm > champion confirm_score + MARGIN
  (base confirm = 0.8414) -> promote via lab/board.py, then run FULL SOB (text+image+audio) on the promoted model.
- Stops launching new work after STOP_UTC; exits when idle after that.
Run:  cd ~/ig && setsid nohup .venv-train/bin/python lab/autopilot.py > logs/autopilot.log 2>&1 < /dev/null &
"""
import json, os, re, shutil, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB, Q = ROOT / "lab", ROOT / "lab" / "queue"
PY_TRAIN, PY_VLLM = ROOT / ".venv-train/bin/python", ROOT / ".venv-vllm/bin/python"
MARGIN, BASE_CONFIRM = 0.008, 0.8414
GPUS = [0, 1, 2]
STOP_UTC = os.environ.get("AUTOPILOT_STOP_UTC", "13:00")
jobs = {}  # gpu -> dict(kind, exp, id, stage, proc)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def board(*args):
    r = subprocess.run(["python3", str(LAB / "board.py"), *args], capture_output=True, text=True, cwd=ROOT)
    log("board", args[0], (r.stdout + r.stderr).strip()[:200])
    return r.stdout


def champion():
    c = json.loads((LAB / "champion.json").read_text())
    c.setdefault("confirm_score", BASE_CONFIRM)
    return c


def finding(line):
    with open(LAB / "findings.md", "a") as f:
        f.write(f"- [autopilot] {line}\n")


def gpu_idle(g):
    if g in jobs:
        return False
    # any experiment process assigned to this GPU (incl. between its stages, or a chained launcher) => busy
    ps = subprocess.run(["pgrep", "-af", "scripts/run.py"], capture_output=True, text=True).stdout
    if re.search(rf"--gpu {g}(\s|$|\D)", ps):
        return False
    out = subprocess.run(["nvidia-smi", "-i", str(g), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    return out.isdigit() and int(out) < 1500


def result(exp, stage):
    p = ROOT / "runs" / (exp if stage == "quick" else f"{exp}_confirm") / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


def launch_run(g, exp, bid, stage):
    lf = open(ROOT / "logs" / f"{exp}_{stage}.ap.log", "w")
    proc = subprocess.Popen([str(PY_TRAIN), "scripts/run.py", "--exp", f"lab/exps/{exp}.yaml", "--gpu", str(g),
                             "--stage", stage], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    jobs[g] = {"kind": "run", "exp": exp, "id": bid, "stage": stage, "proc": proc}
    log(f"GPU{g} launch {exp} {stage} (board #{bid})")


def launch_fullsob(g, exp, model):
    run = f"runs/fullsob_{exp}"
    cmd = " && ".join([f"{PY_VLLM} eval/sob_eval.py infer --model {model} --run {run} --modality {m} --max-model-len {L}"
                       for m, L in (("text", 32768), ("image", 32768), ("audio", 131072))] +
                      [f"{PY_VLLM} eval/sob_eval.py score --run {run}"])
    lf = open(ROOT / "logs" / f"fullsob_{exp}.log", "w")
    proc = subprocess.Popen(cmd, shell=True, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)))
    jobs[g] = {"kind": "fullsob", "exp": exp, "proc": proc}
    log(f"GPU{g} launch FULL SOB for {exp} ({model})")


def handle_done(g, j, pending_fullsob):
    exp, bid, stage = j["exp"], j["id"], j["stage"]
    r = result(exp, stage)
    ch = champion()
    if not r or r.get("status") != "ok":
        err = (r or {}).get("error", "no result.json")
        board("finish", "--id", str(bid), "--status", "crash", "--lesson", f"autopilot: {stage} crashed: {err}"[:250])
        finding(f"{exp} {stage} CRASH: {err}")
        return None
    s = r["score"]
    if stage == "quick":
        d = round(s - ch["score"], 4)
        if d > MARGIN:
            log(f"{exp} quick {s} (+{d}) -> confirm")
            finding(f"{exp} quick {s} (Δ{d:+} vs champ#{ch['id']}) -> confirm")
            return ("confirm", exp, bid)
        board("finish", "--id", str(bid), "--status", "lost" if d <= 0 else "inconclusive", "--score", str(s),
              "--delta", str(d), "--lesson", f"autopilot quick: val_acc {r.get('val_acc')} json_pass {r.get('json_pass')} perfect {r.get('perfect')}")
        finding(f"{exp} quick {s} (Δ{d:+} vs champ#{ch['id']}) -> {'lost' if d <= 0 else 'inconclusive'}")
        return None
    # confirm
    d = round(s - ch["confirm_score"], 4)
    q = result(exp, "quick") or {}
    qs = q.get("score", 0)
    if d > MARGIN and qs > ch["score"]:
        out = board("promote", "--id", str(bid), "--score", str(qs), "--config", f"lab/exps/{exp}.yaml",
                    "--expect-champion", str(ch["id"]))
        if "PROMOTED" in out:
            c = champion()
            c.update(confirm_score=s, model=r.get("model"), practice=r.get("practice"), exp=exp)
            (LAB / "champion.json").write_text(json.dumps(c, indent=2))
            board("finish", "--id", str(bid), "--status", "won", "--score", str(qs), "--delta",
                  str(round(qs - ch["score"], 4)), "--lesson", f"autopilot: confirm {s} (Δ{d:+} vs {ch['confirm_score']}) PROMOTED")
            finding(f"{exp} PROMOTED: quick {qs}, confirm {s} (Δ{d:+}), practice {r.get('practice')}")
            pending_fullsob.append((exp, r.get("model")))
            return None
    board("finish", "--id", str(bid), "--status", "inconclusive", "--score", str(qs), "--lesson",
          f"autopilot: confirm {s} (Δ{d:+} vs champ confirm {ch['confirm_score']}) did not hold")
    finding(f"{exp} confirm {s} (Δ{d:+}) did not hold")
    return None


def main():
    Q.mkdir(exist_ok=True)
    adopted, seen = [], set()  # agent-launched runs we wait on; rescanned every loop

    def rescan():
        for p in sorted(Q.glob("adopt*.json")):
            try:
                items = json.loads(p.read_text())
            except Exception:  # noqa: BLE001  (file mid-write)
                continue
            for a in items:
                k = (a["exp"], a["stage"])
                if k not in seen:
                    seen.add(k); adopted.append(a); log("adopt", a)
    pending_confirm, pending_fullsob = [], []
    while True:
        rescan()
        now = datetime.now(timezone.utc).strftime("%H:%M")
        stopping = now >= STOP_UTC
        # finished autopilot jobs
        for g, j in list(jobs.items()):
            if j["proc"].poll() is None:
                continue
            del jobs[g]
            if j["kind"] == "fullsob":
                sp = ROOT / "runs" / f"fullsob_{j['exp']}" / "score.json"
                msg = json.loads(sp.read_text())["overall_raw"] if sp.exists() else "FAILED"
                log(f"FULL SOB {j['exp']}: {msg}")
                finding(f"FULL SOB {j['exp']}: Overall {msg} (base 0.8361)")
                continue
            nxt = handle_done(g, j, pending_fullsob)
            if nxt:
                pending_confirm.append(nxt)
        # adopted agent runs that finished (agent processes write result.json themselves)
        for a in list(adopted):
            r = result(a["exp"], a["stage"])
            if r:
                adopted.remove(a)
                nxt = handle_done(None, {"exp": a["exp"], "id": a["id"], "stage": a["stage"]}, pending_fullsob)
                if nxt:
                    pending_confirm.append(nxt)
        # schedule: full SOB first, then confirms, then queue
        for g in GPUS:
            if not gpu_idle(g):
                continue
            if pending_fullsob:
                launch_fullsob(g, *pending_fullsob.pop(0))
            elif pending_confirm:
                _, exp, bid = pending_confirm.pop(0)
                launch_run(g, exp, bid, "confirm")
            elif not stopping:
                items = sorted(Q.glob("*.yaml"))
                if not items:
                    break
                y = items[0]
                exp = y.stem
                txt = y.read_text()
                ap = re.search(r"sig:\s*\"?([^\"\n]+)", txt), re.search(r"hyp:\s*\"?([^\"\n]+)", txt)
                sig = ap[0].group(1).strip() if ap[0] else f"autopilot:{exp}"
                hyp = ap[1].group(1).strip() if ap[1] else exp
                (LAB / "exps" / f"{exp}.yaml").write_text(txt)
                (Q / "done").mkdir(exist_ok=True)
                shutil.move(str(y), Q / "done" / y.name)
                out = board("claim", "--agent", "P", "--sig", sig, "--hyp", f"{exp}: {hyp}")
                m = re.search(r"CLAIMED #(\d+)", out)
                if not m:
                    finding(f"{exp} skipped (board rejected duplicate)")
                    continue
                launch_run(g, exp, int(m.group(1)), "quick")
        if stopping and not jobs and not adopted and not pending_confirm and not pending_fullsob:
            log("stop time reached and idle -> exit")
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
