"""T1 (V5): persistent expert workers vs the old one-subprocess-per-request path. Outside the web (no request to 8010).

  baseline  old path (EXPERT_PERSISTENT_WORKERS=False): every image alone (n=1, as the web calls it) for each of
            the 4 experts, plus one batch of all images per expert. Resumable (checkpoint CSV).
  worker    new path (EXPERT_PERSISTENT_WORKERS=True): one runtime at a time (x2 -> freq -> tex, each stopped
            before the next, to keep VRAM low): worker load time, then every image alone, then one batch.
  compare   |raw diff| and |calibrated diff| per expert (criterion <= 1e-5), timing summary vs T0.

GPU guard: a thread samples nvidia-smi every second; if the memory of this user's processes other than the web
(uvicorn on :8010 and its LLaVA worker) exceeds --vram-limit-mib, the run stops (own children only).

    X2DFD/bin/python tools/v5/expert_parity.py {baseline,worker,compare} --images IMAGES.csv --out DIR
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
EXPERTS = ["blending", "diffusion", "frequency", "texture"]


def web_pids():
    out = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True).stdout
    pids = set()
    for line in out.splitlines():
        if "127.0.0.1:8010 " in line and "pid=" in line:
            pids.add(int(line.split("pid=")[1].split(",")[0]))
    # the web's LLaVA worker is a child of uvicorn
    for p in list(pids):
        kids = subprocess.run(["pgrep", "-P", str(p)], capture_output=True, text=True).stdout.split()
        pids.update(int(k) for k in kids)
    return pids


class VramGuard(threading.Thread):
    def __init__(self, limit_mib, log):
        super().__init__(daemon=True)
        self.limit, self.log, self.peak, self.exceeded, self.stop_flag = limit_mib, log, 0, False, False
        self.web = web_pids()
        self.me = os.getuid()

    def mine(self):
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout
        tot = 0
        for line in q.strip().splitlines():
            pid, mem = [int(x) for x in line.split(",")]
            if pid in self.web:
                continue
            try:
                if os.stat(f"/proc/{pid}").st_uid == self.me:
                    tot += mem
            except FileNotFoundError:
                pass
        return tot

    def run(self):
        while not self.stop_flag:
            m = self.mine()
            self.peak = max(self.peak, m)
            if m > self.limit and not self.exceeded:
                self.exceeded = True
                print(f"VRAM GUARD: {m} MiB > {self.limit} MiB", file=sys.stderr, flush=True)
            time.sleep(1)


def set_mode(persistent):
    from web.backend.app.config import settings
    object.__setattr__(settings, "EXPERT_PERSISTENT_WORKERS", persistent)


def load_rows(path):
    import pandas as pd
    return pd.read_csv(path).to_dict("records") if path.exists() else []


def save_rows(rows, path):
    import pandas as pd
    pd.DataFrame(rows).to_csv(path.with_suffix(".tmp"), index=False)
    path.with_suffix(".tmp").replace(path)


async def run_calls(ec, plan, out_csv, guard, tag):
    rows = load_rows(out_csv)
    done = {(r["expert"], r["mode"], r["image_path"]) for r in rows}
    for expert, mode, paths in plan:
        key = (expert, mode, paths[0] if mode == "single" else "ALL")
        if key in done:
            continue
        if guard.exceeded:
            raise SystemExit("VRAM guard exceeded — stop")
        t0 = time.time()
        res = await ec.compute_expert_scores_batch(expert, [Path(p) for p in paths])
        dt = time.time() - t0
        for p in paths:
            raw, cal = res[str(Path(p).resolve())]
            rows.append(dict(path_kind=tag, expert=expert, mode=mode, image_path=p if mode == "single" else "ALL",
                             scored_path=p, raw=raw, cal=cal, call_s=dt, n=len(paths), vram_peak_mib=guard.peak))
        save_rows(rows, out_csv)
        print(tag, expert, mode, len(paths), f"{dt:.2f}s", f"peak {guard.peak} MiB", flush=True)


def plan_for(experts, paths):
    plan = []
    for e in experts:
        plan += [(e, "single", [p]) for p in paths]
        plan.append((e, "batch", paths))
    return plan


def baseline(a, paths, guard):
    from web.model_worker.expert_client import ExpertClient
    set_mode(False)
    asyncio.run(run_calls(ExpertClient(), plan_for(EXPERTS, paths), a.out / "baseline.csv", guard, "subprocess"))


def worker(a, paths, guard):
    from web.model_worker.expert_client import ExpertClient, PersistentExpertPool
    set_mode(True)
    info = json.loads((a.out / "worker_load.json").read_text()) if (a.out / "worker_load.json").exists() else {}

    async def go():
        ec = ExpertClient()
        for key, (_, _, experts) in PersistentExpertPool.RUNTIMES.items():
            if key in info:
                continue
            pool = ExpertClient._persistent_pool()
            t0 = time.time()
            await pool._start(key)
            info[key] = dict(start_to_ready_s=round(time.time() - t0, 3), hello=pool.load_info[key],
                             vram_peak_after_load_mib=guard.peak)
            await run_calls(ec, plan_for(experts, paths), a.out / "worker.csv", guard, "worker")
            info[key]["vram_peak_mib"] = guard.peak
            await ExpertClient.stop_persistent_workers()
            (a.out / "worker_load.json").write_text(json.dumps(info, indent=1))
            print("runtime", key, info[key], flush=True)
    asyncio.run(go())


def compare(a):
    import numpy as np
    import pandas as pd
    b, w = pd.read_csv(a.out / "baseline.csv"), pd.read_csv(a.out / "worker.csv")
    k = ["expert", "mode", "scored_path"]
    m = b.merge(w, on=k, suffixes=("_old", "_new"))
    m["d_raw"], m["d_cal"] = (m.raw_old - m.raw_new).abs(), (m.cal_old - m.cal_new).abs()
    rows = []
    for (e, mode), g in m.groupby(["expert", "mode"]):
        rows.append(dict(expert=e, mode=mode, n=len(g), max_abs_raw=g.d_raw.max(), max_abs_cal=g.d_cal.max(),
                         pass_1e5=bool(g.d_raw.max() <= 1e-5 and g.d_cal.max() <= 1e-5)))
    par = pd.DataFrame(rows)
    # old batch vs old single: is a batch-size effect present at all?
    bs = b[b["mode"] == "single"].merge(b[b["mode"] == "batch"], on=["expert", "scored_path"], suffixes=("_s", "_b"))
    batch_eff = bs.assign(d=(bs.raw_s - bs.raw_b).abs()).groupby("expert").d.max().to_dict()
    t = []
    for kind, d in (("subprocess (cũ)", b), ("worker (mới)", w)):
        s = d[d["mode"] == "single"].drop_duplicates(["expert", "image_path"])
        for e, g in s.groupby("expert"):
            t.append(dict(path=kind, expert=e, n=len(g), median_s=float(np.median(g.call_s)),
                          p90_s=float(np.quantile(g.call_s, .9)), max_s=float(g.call_s.max())))
    tim = pd.DataFrame(t)
    par.to_csv(a.out / "parity.csv", index=False)
    tim.to_csv(a.out / "timing_single.csv", index=False)
    res = dict(n_pairs=len(m), all_pass=bool(par.pass_1e5.all()), parity=rows, batch_effect_old_max_abs_raw=batch_eff,
               load=json.loads((a.out / "worker_load.json").read_text()))
    (a.out / "compare.json").write_text(json.dumps(res, indent=1, default=float))
    print(par.to_string(index=False))
    print("batch effect (old path, single vs batch):", batch_eff)
    print(tim.to_string(index=False))
    print(json.dumps(res["load"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "worker", "compare"])
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vram-limit-mib", type=int, default=8192)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "command.txt", "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S UTC ", time.gmtime()) + " ".join([sys.executable] + sys.argv) + "\n")
    if a.stage == "compare":
        return compare(a)
    import pandas as pd
    paths = [str(Path(p).resolve()) for p in pd.read_csv(a.images).image_path]
    guard = VramGuard(a.vram_limit_mib, a.out / "vram.log")
    guard.start()
    try:
        (baseline if a.stage == "baseline" else worker)(a, paths, guard)
    finally:
        guard.stop_flag = True
        print("VRAM peak (mine, excl. web):", guard.peak, "MiB", flush=True)
        with open(a.out / "vram_peak.txt", "a") as f:
            f.write(f"{a.stage} {guard.peak} MiB exceeded={guard.exceeded}\n")


if __name__ == "__main__":
    main()
