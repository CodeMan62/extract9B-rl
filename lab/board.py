"""Shared lab board for parallel autoresearch (2 agents). All writes are flock-protected.

  python lab/board.py claim  --agent A --sig "mix.null_frac:up" --hyp "more null examples" [--parent ID]
  python lab/board.py finish --id 12 --status won|lost|crash|inconclusive --score 0.812 --delta 0.006 --lesson "..."
  python lab/board.py list   [--last 30]
  python lab/board.py champion                      # show current champion
  python lab/board.py promote --id 12 --score 0.812 --config runs/exp012/experiment.yaml --expect-champion 7
"""
import argparse, fcntl, json, shutil, sys, time
from contextlib import contextmanager
from pathlib import Path

LAB = Path(__file__).resolve().parent
BOARD, LOCK, CHAMP = LAB / "board.jsonl", LAB / ".lock", LAB / "champion.json"


@contextmanager
def locked():
    LOCK.touch()
    with open(LOCK) as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def rows():
    return [json.loads(l) for l in BOARD.read_text().splitlines() if l.strip()] if BOARD.exists() else []


def write(rs):
    tmp = BOARD.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rs))
    tmp.replace(BOARD)


def champion():
    return json.loads(CHAMP.read_text()) if CHAMP.exists() else {"id": 0, "score": None, "config": None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["claim", "finish", "list", "champion", "promote"])
    for a in ["--agent", "--sig", "--hyp", "--status", "--lesson", "--config"]:
        p.add_argument(a)
    for a in ["--id", "--parent", "--last", "--expect-champion"]:
        p.add_argument(a, type=int)
    for a in ["--score", "--delta"]:
        p.add_argument(a, type=float)
    a = p.parse_args()

    with locked():
        rs, ch = rows(), champion()
        if a.cmd == "claim":
            # reject duplicates: same signature already running/won, or lost against the SAME champion
            for r in rs:
                if r["sig"] == a.sig and (r["status"] in ("claimed", "won") or
                                          (r["status"] in ("lost", "inconclusive") and r["champion"] == ch["id"])):
                    print(f"REJECT duplicate of #{r['id']} ({r['status']}, agent {r['agent']}): {r['hyp']}")
                    sys.exit(2)
            nid = max([r["id"] for r in rs], default=0) + 1
            rs.append({"id": nid, "agent": a.agent, "sig": a.sig, "hyp": a.hyp, "champion": ch["id"],
                       "parent": a.parent, "status": "claimed", "t": time.strftime("%H:%M:%S")})
            write(rs)
            print(f"CLAIMED #{nid} (champion #{ch['id']})")
        elif a.cmd == "finish":
            for r in rs:
                if r["id"] == a.id:
                    r.update(status=a.status, score=a.score, delta=a.delta, lesson=a.lesson,
                             t_end=time.strftime("%H:%M:%S"))
            write(rs)
            print(f"FINISHED #{a.id} {a.status}")
        elif a.cmd == "promote":
            if a.expect_champion is not None and ch["id"] != a.expect_champion:
                print(f"STALE: champion moved to #{ch['id']} (score {ch['score']}); re-test on new champion first")
                sys.exit(3)
            if ch["score"] is not None and a.score <= ch["score"]:
                print(f"REJECT: {a.score} <= champion {ch['score']}")
                sys.exit(4)
            dst = LAB / "champion.yaml"
            shutil.copy(a.config, dst)
            CHAMP.write_text(json.dumps({"id": a.id, "score": a.score, "config": str(dst),
                                         "prev": ch["id"], "t": time.strftime("%H:%M:%S")}, indent=2))
            print(f"PROMOTED #{a.id} -> champion (score {a.score})")
        elif a.cmd == "champion":
            print(json.dumps(ch, indent=2))
        elif a.cmd == "list":
            for r in rs[-(a.last or 40):]:
                print(f"#{r['id']:>3} {r['agent']} {r['status']:<12} champ#{r['champion']:<3} "
                      f"score={r.get('score')} d={r.get('delta')} | {r['sig']} | {r['hyp']} | {r.get('lesson') or ''}")


if __name__ == "__main__":
    main()
