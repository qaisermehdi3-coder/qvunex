"""Per-second KV / preemption pattern from prefixlift v6 kv-TAG.txt files.

For each run: seconds where vllm:num_preemptions_total went up between two samples,
and how many of those also had running drop and waiting rise, plus KV at that second.
Unknown stays unknown (no samples -> 'no samples'; no preemption series -> 'no counter').
Usage: python3 -I kvpattern.py RUN_DIR
"""
import glob
import os
import sys


def load(path):
    by_ts = {}
    for line in open(path):
        p = line.split()
        if len(p) < 3:
            continue
        try:
            ts, v = float(p[0]), float(p[-1])
        except ValueError:
            continue
        name = p[1].split("{")[0]
        by_ts.setdefault(ts, {}).setdefault(name, []).append(v)
    out = []
    for ts in sorted(by_ts):
        s = by_ts[ts]
        get = lambda n, f: f(s[n]) if s.get(n) else None
        out.append({
            "ts": ts,
            "kv": get("vllm:kv_cache_usage_perc", lambda xs: sum(xs) / len(xs)),
            "run": get("vllm:num_requests_running", sum),
            "wait": get("vllm:num_requests_waiting", sum),
            "pre": get("vllm:num_preemptions_total", sum),
        })
    return out


def main(d):
    for path in sorted(glob.glob(os.path.join(d, "kv-*.txt"))):
        tag = os.path.basename(path)[3:-4]
        s = load(path)
        if not s:
            print(f"{tag:<10} no samples")
            continue
        if all(x["pre"] is None for x in s):
            print(f"{tag:<10} {len(s)} samples, no preemption counter in file")
            continue
        events = []
        for a, b in zip(s, s[1:]):
            if a["pre"] is None or b["pre"] is None:
                continue
            dp = b["pre"] - a["pre"]
            if dp > 0:
                drop = a["run"] is not None and b["run"] is not None and b["run"] < a["run"]
                rise = a["wait"] is not None and b["wait"] is not None and b["wait"] > a["wait"]
                events.append((b["ts"] - s[0]["ts"], dp, drop, rise, b["kv"]))
        total = None if s[0]["pre"] is None or s[-1]["pre"] is None else s[-1]["pre"] - s[0]["pre"]
        both = sum(1 for e in events if e[2] and e[3])
        kvs = [e[4] for e in events if e[4] is not None]
        kvtxt = "n/a" if not kvs else f"KV at those seconds {100 * min(kvs):.0f}-{100 * max(kvs):.0f}%"
        print(f"{tag:<10} {len(s)} samples, preemptions in file {total if total is not None else 'unknown'}, "
              f"{len(events)} seconds with a preemption tick, {both} of them with running down + waiting up, {kvtxt}")


if __name__ == "__main__":
    main(sys.argv[1])
