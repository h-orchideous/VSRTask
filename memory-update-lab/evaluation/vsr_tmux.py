"""Launch VSR in tmux or attach a read-only progress/log viewer to an existing run."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def follow(folder, total, raw=False, pid=None):
    cursors = {}
    last = {}
    while True:
        statuses = [read_json(p) for p in sorted(folder.glob("*.status.json"))]
        scored = [s for s in statuses if s.get("status") == "scored"]
        failed = [s for s in statuses if s.get("status") == "failed"]
        done = {s["sample"] for s in scored + failed}
        stamp = datetime.now().strftime("%H:%M:%S")
        for log in sorted(folder.glob("*.log")):
            name = log.stem
            if raw:
                size = log.stat().st_size
                if size == cursors.get(name):
                    continue
                with log.open("rb") as fp:
                    initial = max(0,size-4096) if name not in done else size
                    fp.seek(cursors.get(name, initial))
                    chunk = fp.read()
                    cursors[name] = fp.tell()
                    if chunk:
                        print(f"\n[{stamp}] {log.name}\n{chunk.decode(errors='replace')}",flush=True)
                continue
            if name in done:
                continue
            snap = read_json(folder / f"{name}.partial.json")
            state = "visual"
            if (folder / f"{name}.memory.json").exists():
                state = "QA"
            elif snap.get("pending_batch"):
                state = "optimizer"
            batches = snap.get("batches", [])
            detail = f"{state}   batches={len(batches)}  committed_frame={snap.get('last_frame', -1)}"
            if last.get(name) != detail:
                print(f"[{stamp}] {name}  {detail}",flush=True)
                last[name] = detail
        if not raw:
            for status in scored + failed:
                name = status["sample"]
                if last.get(name) == "done":
                    continue
                print(f"[{stamp}] {name}  {status['status']}  {status.get('prediction','')}"
                      f"  ref={status.get('reference','')}  {status.get('error','')}",flush=True)
                last[name] = "done"
            if last.get("count") != len(done):
                hits = sum(s['correct'] for s in scored)
                print(f"[{stamp}]  {len(scored)}/{total} scored   {hits} correct   "
                      f"accuracy={hits/len(scored):.2%}   failed={len(failed)}" if scored else
                      f"[{stamp}]  0/{total} scored  failed={len(failed)}",flush=True)
                last["count"] = len(done)
        if failed or len(scored) >= total or (pid and not Path(f"/proc/{pid}").exists()):
            print(f"[{stamp}] viewer finished   {folder}",flush=True)
            return
        time.sleep(2)


def launch(args, extra):
    root = Path(__file__).resolve().parents[1]
    folder = args.output.resolve()
    session = args.session
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", session):
        raise ValueError("Use letters, digits, underscores and hyphens in session names")
    if args.watch and (not folder.is_dir() or extra):
        raise ValueError("Watch an existing run without passing evaluation arguments")
    if not args.watch and folder.exists():
        raise FileExistsError("Choose a fresh output directory for a new experiment")
    target = "=" + session
    def tmux(*command):
        subprocess.run(["tmux", *command], check=True)
    runner = [sys.executable, "-u", "-m", "evaluation.evaluate_vsr_batch", "--output", str(folder)]
    viewers = [sys.executable, "-u", "-m", "evaluation.vsr_tmux", "--output", str(folder)]
    if args.smoke:
        runner.append("--smoke")
        viewers.append("--smoke")
    if args.pid:
        viewers.extend(["--pid", str(args.pid)])
    tmux("new-session", "-d", "-x", "150", "-y", "40", "-s", session, "-n", "progress",
         "-c", str(root), shlex.join(viewers + ["--view", "progress"]))
    tmux("set-option", "-w", "-t", target+":progress", "remain-on-exit", "on")
    tmux("new-window", "-d", "-t", target+":", "-n", "logs", "-c", str(root),
         shlex.join(viewers + ["--view", "logs"]))
    tmux("set-option", "-w", "-t", target+":logs", "remain-on-exit", "on")
    if not args.watch:
        # A worker failure leaves the traceback visible in its own window.
        wrapper = shlex.join(runner + extra) + '; rc=$?; echo "exit_code=$rc"; exit "$rc"'
        tmux("new-window", "-d", "-t", target+":", "-n", "evaluation", "-c", str(root), wrapper)
        tmux("set-option", "-w", "-t", target+":evaluation", "remain-on-exit", "on")
    print("tmux attach -t " + session)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--session", default="vsr-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--view", choices=["progress", "logs"], help=argparse.SUPPRESS)
    parser.add_argument("--pid", type=int, help="Stop watching if this existing process exits")
    opts, forwarded = parser.parse_known_args()
    if opts.view:
        follow(opts.output,3 if opts.smoke else 60,opts.view == "logs",opts.pid)
    else:
        launch(opts,forwarded)
