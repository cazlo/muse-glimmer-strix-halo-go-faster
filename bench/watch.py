#!/usr/bin/env python3
"""Run one GPU job under a watcher that never kills a hung process. On gfx1151 a compute queue can hang, and killing the
hung process can wedge the GPU. If the job shows no progress, runs out of time while the GPU is busy, or the kernel log
reports a GPU problem, the runner is stopped (SIGSTOP), the state is saved, and every later job is refused until a
person removes the STOP file.
usage: watch.py [--timeout S] [--stall S] [--progress FILE]... [--state DIR] -- CMD...
  --timeout S      longest run (default 600)
  --stall S        longest time without progress (default 90)
  --progress FILE  a file or directory that grows while the job works; without it the job is a llama-server runner, and
                   progress is any change in the answer of 127.0.0.1:18080/slots, read every 5 seconds
  --state DIR      where STOP and the saved state go (default ./watch)"""
import glob, json, os, re, signal, subprocess, sys, threading, time, urllib.request
opt = {"--timeout": "600", "--stall": "90", "--state": "watch"}; files = []; a = sys.argv[1:]
while a and a[0] != "--":
    if a[0] == "--progress": files.append(a[1])
    elif a[0] in opt: opt[a[0]] = a[1]
    else: sys.exit(__doc__)
    a = a[2:]
cmd = a[1:]
if not cmd: sys.exit(__doc__)
state = opt["--state"]; os.makedirs(state, exist_ok=True); stop = os.path.join(state, "STOP")
if os.path.exists(stop): sys.exit(f"refused: {stop} exists, an earlier job hung")
BAD = re.compile(r"(amdgpu|kfd|drm).*(reset|timeout|timed out|hang|hung|fault|wedged|error|fail|unmap|preempt)", re.I)
kernel = []
if not subprocess.run(["journalctl", "-k", "-n", "1", "-q", "-o", "cat"], capture_output=True).stdout.strip():
    sys.exit("refused: this user cannot read the kernel log (journalctl -k), so GPU errors would go unnoticed")
log = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "short-iso"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
threading.Thread(target=lambda: [kernel.append(l.rstrip()) for l in log.stdout], daemon=True).start()
def size(p):
    try: return sum(e.stat().st_size for e in os.scandir(p)) if os.path.isdir(p) else os.stat(p).st_size
    except OSError: return -1
def look():
    if files: return [size(f) for f in files]
    try: return urllib.request.urlopen("http://127.0.0.1:18080/slots", timeout=20).read()
    except Exception as e: return type(e).__name__
def busy():
    v = []
    for _ in range(10):
        v += [int(open(f).read()) for f in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")]; time.sleep(0.5)
    return v
def tree(pid):
    kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [pid] + [x for k in kids for x in tree(int(k))]
def freeze(why, load):
    pids = tree(p.pid); info = {}
    for q in pids:
        try: info[q] = {"cmd": open(f"/proc/{q}/cmdline").read().replace("\0", " ")[:300], "threads": [open(f"{t}/stat").read().split(") ")[-1][:1] + " " + open(f"{t}/wchan").read() for t in glob.glob(f"/proc/{q}/task/*")]}
        except OSError: pass
    os.kill(p.pid, signal.SIGSTOP)  # the runner only: its own timeout would kill the server
    json.dump({"why": why, "time": time.strftime("%FT%T%z"), "cmd": cmd, "seconds": round(time.time() - t0), "gpu_busy": load, "kernel": kernel[-50:], "processes": info}, open(stop, "w"), indent=1)
    print(f"# STOPPED: {why}; runner {p.pid} is frozen, nothing was killed, state in {stop}", file=sys.stderr, flush=True)
    while True: time.sleep(60)  # keeps the caller's GPU lock
t0 = last = time.time(); p = subprocess.Popen(cmd); seen = None
while p.poll() is None:
    for _ in range(25):
        time.sleep(0.2)
        if p.poll() is not None: break
    else:
        bad = [l for l in kernel if BAD.search(l)]
        if bad: freeze("kernel log: " + bad[0], busy())
        now = look()
        if now != seen: seen, last = now, time.time()
        late = time.time() - t0 > int(opt["--timeout"]); stuck = time.time() - last > int(opt["--stall"])
        if late or stuck:
            load = busy(); why = "time limit" if late else "no progress"
            if stuck or max(load, default=100) > 5: freeze(why, load)
            print("# time limit with an idle GPU: runner asked to end", file=sys.stderr); p.terminate(); p.wait()
time.sleep(1); log.terminate(); bad = [l for l in kernel if BAD.search(l)]
if bad:
    json.dump({"why": "kernel log after the run", "cmd": cmd, "kernel": bad}, open(stop, "w"), indent=1); print("# STOP: " + bad[0], file=sys.stderr); sys.exit(98)
sys.exit(p.returncode)
