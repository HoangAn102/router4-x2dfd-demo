"""V7 Phase A client (docs/GATE_V7_SPEED.md): call POST /analyze/image with curl, record score + timing.

  run     --base URL --images DIR --out CSV [--warmup 1] [--prepare MODE]
  compare --ref CSV --new CSV            gate: labels identical, median |Δscore| <= 0.01 (per variant dir)
  summary --csv CSV [...]                median / p90 of each stage

curl -w gives the client-side split: time_pretransfer (connect+TLS), upload end ≈ time_pretransfer + size_upload/speed_upload,
time_starttransfer (first response byte), time_total. Server-Timing header gives the server stages.
"""
import argparse, csv, json, statistics, subprocess, sys, tempfile, time
from pathlib import Path

W = ("{\"http\":%{http_code},\"t_pre\":%{time_pretransfer},\"t_start\":%{time_starttransfer},"
     "\"t_total\":%{time_total},\"size_up\":%{size_upload},\"speed_up\":%{speed_upload}}")


def parse_st(h):
    out = {}
    for part in (h or "").split(","):
        bits = [b.strip() for b in part.split(";")]
        if not bits[0]:
            continue
        kv = dict(b.split("=", 1) for b in bits[1:] if "=" in b)
        out[bits[0]] = float(kv["dur"]) if "dur" in kv else kv.get("desc", "").strip('"')
    return out


def call(base, path):
    with tempfile.NamedTemporaryFile("r", suffix=".hdr") as hdr, tempfile.NamedTemporaryFile("r", suffix=".json") as body:
        t0 = time.time()
        p = subprocess.run(["curl", "-s", "-m", "120", "-D", hdr.name, "-o", body.name, "-w", W,
                            "-F", f"file=@{path};type=image/jpeg", f"{base}/analyze/image"],
                           capture_output=True, text=True)
        wall = time.time() - t0
        c = json.loads(p.stdout) if p.stdout.startswith("{") else {"http": 0}
        headers = {}
        for line in Path(hdr.name).read_text(errors="replace").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        try:
            data = json.loads(Path(body.name).read_text())
        except Exception:
            data = {}
    t_up = c.get("t_pre", 0) + (c.get("size_up", 0) / c["speed_up"] if c.get("speed_up") else 0)
    fin, exp, rt = data.get("final") or {}, data.get("expert") or {}, data.get("router") or {}
    return dict(image=str(path), http=c.get("http"), verdict=fin.get("verdict"), score=fin.get("continuous_score"),
                expert=rt.get("selected_expert"), expert_cal=exp.get("calibrated_score"),
                face_crop=(data.get("provenance") or {}).get("face_crop"),
                t_total=c.get("t_total"), t_pre=c.get("t_pre"), t_upload_end=round(t_up, 4), t_first_byte=c.get("t_start"),
                size_up=c.get("size_up"), wall=round(wall, 4),
                server_timing=json.dumps(parse_st(headers.get("server-timing"))),
                timing_ms=json.dumps(data.get("timing_ms") or {}),
                error=(data.get("error") or {}).get("code"))


def cmd_run(a):
    imgs = sorted(p for p in Path(a.images).rglob("*.jpg"))
    rows = []
    for i in range(a.warmup):
        call(a.base, imgs[0])
    for p in imgs:
        r = call(a.base, p)
        r["variant"] = p.parent.name
        rows.append(r)
        print(p.name, r["http"], r["verdict"], r["score"], r["t_total"], flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def load(p):
    return {Path(r["image"]).parent.name + "/" + Path(r["image"]).name: r for r in csv.DictReader(open(p))}


def cmd_compare(a):
    ref, new = load(a.ref), load(a.new)
    res, ok = {}, True
    for var in sorted({k.split("/")[0] for k in ref}):
        keys = sorted(k for k in ref if k.startswith(var + "/"))
        miss = [k for k in keys if k not in new or new[k]["http"] != "200" or ref[k]["http"] != "200"]
        ks = [k for k in keys if k not in miss]
        same = sum(ref[k]["verdict"] == new[k]["verdict"] for k in ks)
        d = [abs(float(ref[k]["score"]) - float(new[k]["score"])) for k in ks]
        de = [abs(float(ref[k]["expert_cal"]) - float(new[k]["expert_cal"])) for k in ks]
        med = statistics.median(d) if d else None
        g = (not miss) and same == len(keys) and med is not None and med <= 0.01
        ok &= g
        res[var] = dict(n=len(keys), missing_or_error=miss, labels_same=same, median_abs_dscore=med,
                        max_abs_dscore=max(d) if d else None, median_abs_dexpert=statistics.median(de) if de else None,
                        expert_changed=sum(ref[k]["expert"] != new[k]["expert"] for k in ks), gate=g)
    out = dict(ref=a.ref, new=a.new, per_variant=res, gate=ok)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    sys.exit(0 if ok else 1)


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(p * (len(v) - 1))))] if v else None


def cmd_summary(a):
    out = {}
    for path in a.csv:
        rows = [r for r in csv.DictReader(open(path)) if r["http"] == "200"]
        cols = {"client_total": [float(r["t_total"]) * 1000 for r in rows],
                "client_upload_end": [float(r["t_upload_end"]) * 1000 for r in rows],
                "client_connect": [float(r["t_pre"]) * 1000 for r in rows]}
        for r in rows:
            for k, v in json.loads(r["server_timing"]).items():
                if isinstance(v, float):
                    cols.setdefault("st_" + k, []).append(v)
        # network + proxy overhead = client total - server total
        cols["client_minus_server"] = [float(r["t_total"]) * 1000 - json.loads(r["server_timing"]).get("server", float("nan"))
                                       for r in rows if "server" in json.loads(r["server_timing"])]
        edges = sorted({json.loads(r["server_timing"]).get("edge") for r in rows} - {None})
        out[path] = dict(n=len(rows), edges=edges, **{k: dict(median=round(statistics.median(v), 1), p90=round(q(v, .9), 1))
                                                      for k, v in cols.items() if v})
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


ap = argparse.ArgumentParser()
sp = ap.add_subparsers(dest="cmd", required=True)
r = sp.add_parser("run"); r.add_argument("--base", required=True); r.add_argument("--images", required=True)
r.add_argument("--out", required=True); r.add_argument("--warmup", type=int, default=1)
c = sp.add_parser("compare"); c.add_argument("--ref", required=True); c.add_argument("--new", required=True); c.add_argument("--json")
s = sp.add_parser("summary"); s.add_argument("--csv", nargs="+", required=True); s.add_argument("--json")
a = ap.parse_args()
{"run": cmd_run, "compare": cmd_compare, "summary": cmd_summary}[a.cmd](a)
