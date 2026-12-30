#!/usr/bin/env python3
"""gaincheck.py - did a change actually make LLM serving faster?

Compares a baseline and a candidate measured at several concurrency levels and
returns GAIN, NO GAIN or INSUFFICIENT EVIDENCE for one bar:

    candidate output tokens/s >= 1.05 x baseline, for the same workload mix,
    with p95 latency <= 8 s at every concurrency level the mix uses.

Standard library only, no network, no GPU.

  python3 gaincheck.py --demo                  # real RTX 5090 runs + labelled synthetic cases
  python3 gaincheck.py runs.csv --mix 16:0.5,64:0.5
  python3 gaincheck.py --example-csv > runs.csv    # template with the real rows

runs.csv columns (one row per arm, concurrency level and repeat):
  arm                  baseline or candidate
  concurrency          requests in flight at once (closed loop)
  output_tok_per_s     measured output tokens per second at that level
  latency_p95_s        p95 whole-request latency, seconds
optional:
  repeat               repeat number (several rows per level -> spread is measured)
  requests_done        requests finished in the window (-> window quantization bound)
  host                 machine id (different hosts -> host spread is added)
  prompt_tokens, output_tokens   checked to be equal across arms (same workload)

How the verdict is reached:
  1. Same workload: both arms must have every level in the mix, and the same
     prompt/output lengths if given. Otherwise INSUFFICIENT EVIDENCE.
  2. Latency gate: the candidate must meet p95 <= 8 s at every level in the mix,
     or it is NO GAIN. If the baseline misses the gate, there is no valid
     baseline throughput at that mix: INSUFFICIENT EVIDENCE.
  3. Score = sum(weight x tok/s) over the mix, for each arm. Ratio = cand / base.
  4. Uncertainty per arm and level, added conservatively:
       - spread across repeats (+- half of max-min, over the mean), if there are 2+ repeats
       - window quantization: with synchronized closed-loop requests the count of
         finished requests moves in steps of about one "wave" = concurrency
         requests, so +-concurrency/requests_done (a worst-case bound)
       - host spread (default 2%, --host-noise) if the arms ran on different hosts
     (2+ repeats: +- half their range replaces the quantization bound.)
     If there is no repeat and no requests_done, the run's own noise is unknown and
     the verdict cannot be GAIN or NO GAIN unless --noise is given.
  5. GAIN if the low end of the ratio is >= 1.05; NO GAIN if the high end is < 1.05;
     otherwise INSUFFICIENT EVIDENCE.
"""
import argparse
import csv
import sys
from collections import defaultdict

BAR = 1.05
P95_LIMIT = 8.0

# Real rows, copied from benchmarks/corpus/served-runs.csv (planb.sh, vLLM 0.27.1,
# Qwen2.5-7B-Instruct bf16, ~512 prompt tokens, 256 output tokens, ignore_eos,
# closed loop, ~60 s window per level, one run per level).
REAL_5090 = [
    # arm, host, concurrency, tok/s, p95 s, requests_done
    ("baseline", "vast m:143238 (7 Nov)", 1, 101, 2.51, 24),
    ("baseline", "vast m:143238 (7 Nov)", 4, 379, 2.67, 92),
    ("baseline", "vast m:143238 (7 Nov)", 16, 1208, 3.50, 288),
    ("baseline", "vast m:143238 (7 Nov)", 64, 2901, 6.18, 720),
    ("candidate", "vast m:149848 (8 Nov)", 1, 99, 2.51, 24),
    ("candidate", "vast m:149848 (8 Nov)", 4, 380, 2.65, 92),
    ("candidate", "vast m:149848 (8 Nov)", 16, 1209, 3.69, 288),
    ("candidate", "vast m:149848 (8 Nov)", 64, 3026, 6.00, 762),
    ("candidate", "vast m:149848 (8 Nov)", 256, 3781, 24.27, 993),
]


def real_rows():
    return [dict(arm=a, host=h, concurrency=c, output_tok_per_s=t, latency_p95_s=p,
                 requests_done=n, repeat=1, prompt_tokens=512, output_tokens=256)
            for a, h, c, t, p, n in REAL_5090]


def parse_mix(text):
    mix = {}
    for part in text.split(","):
        c, w = part.split(":")
        mix[int(c)] = float(w)
    total = sum(mix.values())
    if total <= 0:
        sys.exit("mix weights must add up to more than 0")
    return {c: w / total for c, w in mix.items()}


def num(v):
    if v is None or v == "":
        return None
    return float(v)


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(dict(
                arm=r["arm"].strip().lower(), concurrency=int(float(r["concurrency"])),
                output_tok_per_s=float(r["output_tok_per_s"]), latency_p95_s=float(r["latency_p95_s"]),
                repeat=r.get("repeat") or 1, requests_done=num(r.get("requests_done")),
                host=(r.get("host") or "").strip(), prompt_tokens=num(r.get("prompt_tokens")),
                output_tokens=num(r.get("output_tokens"))))
    return rows


def level_stats(rows):
    """per (arm, concurrency): mean tok/s, worst p95, relative uncertainty, notes"""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["arm"], r["concurrency"])].append(r)
    out = {}
    for key, g in groups.items():
        tps = [r["output_tok_per_s"] for r in g]
        mean = sum(tps) / len(tps)
        u, known = 0.0, False
        notes = []
        dones = [r["requests_done"] for r in g if r.get("requests_done")]
        if len(g) >= 2:
            # repeats already contain window and run-to-run effects: +- half the range
            u = (max(tps) - min(tps)) / (2 * mean)
            known = True
            notes.append(f"{len(g)} repeats, range {100 * (max(tps) - min(tps)) / mean:.1f}% (+-{100 * u:.1f}%)")
        elif dones:
            u = key[1] / min(dones)
            known = True
            notes.append(f"one run: window quantization bound +-{100 * u:.1f}% "
                         f"(one wave of {key[1]} requests out of {min(dones):.0f})")
        out[key] = dict(tps=mean, p95=max(r["latency_p95_s"] for r in g), u=u, known=known,
                        notes=notes, hosts={r.get("host", "") for r in g},
                        prompt={r.get("prompt_tokens") for r in g},
                        outlen={r.get("output_tokens") for r in g})
    return out


def judge(rows, mix, host_noise=0.02, noise=None, quiet=False):
    say = (lambda *a: None) if quiet else print
    st = level_stats(rows)
    reasons = []
    for c in mix:
        for arm in ("baseline", "candidate"):
            if (arm, c) not in st:
                reasons.append(f"{arm} has no run at concurrency {c}")
    if reasons:
        return "INSUFFICIENT EVIDENCE", reasons
    for c in mix:
        b, k = st[("baseline", c)], st[("candidate", c)]
        if (None not in b["prompt"] | k["prompt"] and b["prompt"] != k["prompt"]) or \
           (None not in b["outlen"] | k["outlen"] and b["outlen"] != k["outlen"]):
            reasons.append(f"concurrency {c}: prompt/output lengths differ between arms (not the same workload)")
    if reasons:
        return "INSUFFICIENT EVIDENCE", reasons

    say("  level   weight   baseline tok/s (p95)    candidate tok/s (p95)   ratio")
    for c in sorted(mix):
        b, k = st[("baseline", c)], st[("candidate", c)]
        say(f"  {c:>5}   {mix[c]:>6.2f}   {b['tps']:>8,.0f} ({b['p95']:>5.2f} s)     "
            f"{k['tps']:>8,.0f} ({k['p95']:>5.2f} s)     {k['tps'] / b['tps']:.3f}")

    fail_c = [c for c in mix if st[("candidate", c)]["p95"] > P95_LIMIT]
    if fail_c:
        return "NO GAIN", [f"candidate p95 above {P95_LIMIT:g} s at concurrency {fail_c}"]
    fail_b = [c for c in mix if st[("baseline", c)]["p95"] > P95_LIMIT]
    if fail_b:
        return "INSUFFICIENT EVIDENCE", [f"baseline p95 above {P95_LIMIT:g} s at concurrency {fail_b}: "
                                         "no valid baseline throughput for this mix"]

    hosts_differ = any(st[("baseline", c)]["hosts"] != st[("candidate", c)]["hosts"] for c in mix)
    score, low_high = {}, {}
    unknown = False
    for arm in ("baseline", "candidate"):
        s = lo = hi = 0.0
        for c, w in mix.items():
            x = st[(arm, c)]
            u = x["u"]
            if not x["known"]:
                if noise is None:
                    unknown = True
                u = noise or 0.0
            if hosts_differ:
                u += host_noise / 2
            s += w * x["tps"]
            lo += w * x["tps"] * (1 - u)
            hi += w * x["tps"] * (1 + u)
        score[arm], low_high[arm] = s, (lo, hi)
    ratio = score["candidate"] / score["baseline"]
    r_lo = low_high["candidate"][0] / low_high["baseline"][1]
    r_hi = low_high["candidate"][1] / low_high["baseline"][0]
    reasons = [f"mix-weighted output tok/s: baseline {score['baseline']:,.0f}, candidate {score['candidate']:,.0f}, "
               f"ratio {ratio:.3f} ({100 * (ratio - 1):+.1f}%), plausible range {r_lo:.3f} to {r_hi:.3f}"]
    for c in sorted(mix):
        for arm in ("baseline", "candidate"):
            if st[(arm, c)]["notes"]:
                reasons.append(f"{arm} @ {c}: " + "; ".join(st[(arm, c)]["notes"]))
    if hosts_differ:
        reasons.append(f"arms ran on different hosts: +-{100 * host_noise:.0f}% host spread added, and a "
                       "difference may be the machine, not the change")
    if unknown:
        reasons.append("no repeats and no request counts: run-to-run noise unknown (give --noise or repeat)")
        return "INSUFFICIENT EVIDENCE", reasons
    if r_lo >= BAR:
        return "GAIN", reasons
    if r_hi < BAR:
        return "NO GAIN", reasons
    reasons.append(f"the {100 * (BAR - 1):.0f}% bar lies inside the plausible range")
    return "INSUFFICIENT EVIDENCE", reasons


def show(title, rows, mix, **kw):
    print(f"\n== {title}")
    print("   mix: " + ", ".join(f"{c} at once x{w:.2f}" for c, w in sorted(mix.items())))
    verdict, reasons = judge(rows, mix, **kw)
    print(f"   VERDICT: {verdict}")
    for r in reasons:
        print(f"   - {r}")
    return verdict


def synthetic(base_tps, cand_tps, base_p95, cand_p95, repeats=1, requests=None, jitter=0.0):
    """labelled SYNTHETIC rows: same host, optional repeats with +-jitter"""
    rows = []
    offsets = [0.0] if repeats == 1 else [(-jitter + 2 * jitter * i / (repeats - 1)) for i in range(repeats)]
    for arm, tps, p95 in (("baseline", base_tps, base_p95), ("candidate", cand_tps, cand_p95)):
        for c in tps:
            for i, o in enumerate(offsets):
                rows.append(dict(arm=arm, host="synthetic", concurrency=c, output_tok_per_s=tps[c] * (1 + o),
                                 latency_p95_s=p95[c], repeat=i + 1,
                                 requests_done=None if requests is None else requests[c],
                                 prompt_tokens=512, output_tokens=256))
    return rows


def demo():
    print("gaincheck demo. Bar: candidate >= 1.05 x baseline output tok/s, same mix, p95 <= 8 s at every level used.")
    r = real_rows()
    show("REAL: RTX 5090, 7 Nov host vs 8 Nov host, 64 at once (the question)", r, {64: 1.0})
    show("REAL: same runs, a chat-like mix (mostly low concurrency)", r, {1: 0.4, 4: 0.4, 16: 0.2})
    # fake win: compare different concurrency levels
    b64 = [x for x in r if x["arm"] == "baseline" and x["concurrency"] == 64][0]
    c256 = [x for x in r if x["arm"] == "candidate" and x["concurrency"] == 256][0]
    print("\n== REAL, MISUSED: baseline at 64 at once vs candidate at 256 at once")
    print(f"   naive ratio {c256['output_tok_per_s'] / b64['output_tok_per_s']:.2f}x "
          f"({b64['output_tok_per_s']:,} -> {c256['output_tok_per_s']:,} tok/s): looks like a big win,")
    print("   but the candidate was simply given more requests at once, and its p95 is "
          f"{c256['latency_p95_s']} s. gaincheck refuses it:")
    v2, why2 = judge(r, {256: 1.0}, quiet=True)
    print(f"   same-level check at 256 -> {v2}: {why2[0]}")

    lo_tps = {1: 100, 16: 1200, 64: 2900}
    # SYNTHETIC A: candidate faster at low concurrency, slower at high
    cand = {1: 112, 16: 1270, 64: 2810}
    p95 = {1: 2.5, 16: 3.5, 64: 6.2}
    syn = synthetic(lo_tps, cand, p95, p95, repeats=3, jitter=0.005)
    show("SYNTHETIC A (labelled): +12% at 1, +6% at 16, -3% at 64, 3 repeats each; chat mix", syn, {1: 0.6, 16: 0.4})
    show("SYNTHETIC A (labelled): same runs, batch mix -> the same change looks like a loss", syn, {16: 0.3, 64: 0.7})

    # SYNTHETIC B: a real +8% gain at 64 hidden by short windows / one run
    cand_b = {1: 100, 16: 1200, 64: 3132}
    syn_b1 = synthetic(lo_tps, cand_b, p95, p95, repeats=1, requests={1: 24, 16: 288, 64: 450})
    show("SYNTHETIC B (labelled): true +8% at 64, one short run each", syn_b1, {64: 1.0})
    syn_b2 = synthetic(lo_tps, cand_b, p95, p95, repeats=3, jitter=0.005, requests={1: 72, 16: 864, 64: 2160})
    show("SYNTHETIC B (labelled): same true +8%, same host, 3 repeats within 1%", syn_b2, {64: 1.0})

    # SYNTHETIC C: throughput up but latency gate broken
    cand_c = {1: 100, 16: 1250, 64: 3300}
    syn_c = synthetic(lo_tps, cand_c, p95, {1: 2.5, 16: 3.6, 64: 9.1}, repeats=3, jitter=0.005)
    show("SYNTHETIC C (labelled): +14% tok/s at 64 but p95 9.1 s", syn_c, {16: 0.5, 64: 0.5})

    print("""
What to rerun to be confident about the 5090 question:
  - both configurations on the SAME machine, alternating A, B, A, B in one session
    (the 7 Nov and 8 Nov runs were different hosts, CPUs and prices)
  - 3+ repeats per level, windows long enough for 2,000+ finished requests at 64
    (the 60 s windows held ~720, so one wave of 64 requests is ~9% of the count)
  - same vLLM build, model, prompts (fixed seed), output length and warm-up
  - record vLLM /metrics (running, waiting, KV use, preemptions) so a change in
    throughput comes with a reason, and an open-loop (arrival-rate) run as well
""")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--mix", default="64:1", help="concurrency:weight,... e.g. 16:0.5,64:0.5")
    ap.add_argument("--host-noise", type=float, default=0.02)
    ap.add_argument("--noise", type=float, help="assumed run-to-run spread when there are no repeats")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--example-csv", action="store_true", help="print a CSV template (the real 5090 runs)")
    a = ap.parse_args(argv)
    if a.example_csv:
        w = csv.writer(sys.stdout)
        w.writerow(["arm", "host", "concurrency", "repeat", "output_tok_per_s", "latency_p95_s",
                    "requests_done", "prompt_tokens", "output_tokens"])
        for r in real_rows():
            w.writerow([r["arm"], r["host"], r["concurrency"], r["repeat"], r["output_tok_per_s"],
                        r["latency_p95_s"], r["requests_done"], r["prompt_tokens"], r["output_tokens"]])
        return
    if a.demo or not a.csv:
        demo()
        return
    show(a.csv, load_csv(a.csv), parse_mix(a.mix), host_noise=a.host_noise, noise=a.noise)


if __name__ == "__main__":
    main()
