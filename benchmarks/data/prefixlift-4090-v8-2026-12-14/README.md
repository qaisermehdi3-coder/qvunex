# Shared head, unique tail: does the prefix-cache lift survive? (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh) v8, 14 Dec 2026 IST (13 Dec 21:28 UTC). It has the same long shape and the same warm restart as [v7](../prefixlift-4090-v7-2026-12-14/), and adds a middle arm, suggested by Qingfeng on dev.to:

- **u-N:** unique prompts (Spheron's client as shipped)
- **s-N:** one prompt repeated, prefix cache on
- **p-N (new):** every request starts with the same 855-word head and ends with its own short tail: "Request" plus a random id, 25 random words and the same closing instruction. To the prefix cache this looks like a shared system prompt with a different user question. Here the head is the start of the user message rather than a separate system message; the cache only sees tokens, so it is reused the same way.

The cache-off arm was skipped (`PL_CACHEOFF=0`); v7 had settled it. The report header still lists cache-off levels even though that arm did not run.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, driver 615.71.09, vast.ai machine m:136736 (host 34031, listed in Sweden: the v6 machine), AMD EPYC 7443 (48 threads), $0.444/hour
- vLLM 0.27.1 (official image), `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16), `--max-model-len 4096`, everything else default
- Client: `benchmark.py` at 323d10a (md5 8d90eac7), `--input-words 880 --max-tokens 1000`, temperature 0, streaming, 4 warm-up requests excluded, 16 requests per level up to 8, then 2 x the level
- Script `prefixlift.sh` md5 0aea1c1c, started with `PL_WORDS=880 PL_MAXTOK=1000 PL_CACHEOFF=0`
- First start (not measured): 44,688 KV tokens. Warm restart: **51,168**. Every arm ran on the warm server

Prompts were 948 to 953 tokens (u, s) and about 958 tokens (p). Prefix-cache hits: unique 3%, repeated 94 to 99%, shared head 87 to 91%. 0 errors in every run.

## Results

Output tokens per second, unique / repeated / shared head, preemptions in brackets when not 0:

- 8: 387.6 / 424.0 / 443.4
- 12: 545.8 / 632.4 / 627.9
- 16: 708.2 / 811.5 / 833.2
- 20: 804.2 / 943.5 / 952.0
- 24: 916.6 / 1,066.3 / 1,131.1
- 28: 1,031.2 / 1,232.3 / 1,235.7
- 32: 1,110.1 (5) / 1,420.7 / 1,394.7
- 32 again, other order: unique 1,097.0 (6) / repeated 1,389.1
- 48: repeated 1,947.9 / shared head 1,913.7
- 56: repeated 2,136.1 / shared head 1,999.1 (13)
- 64: repeated 2,352.8 (3) / shared head 1,921.4 (43)

Over unique, 8 to 32 at once:

- Repeated: +9.4%, +15.9%, +14.6%, +17.3%, +16.3%, +19.5%, +28.0%
- Shared head: +14.4%, +15.0%, +17.7%, +18.4%, +23.4%, +19.8%, +25.6%

**Knees:**

- Unique: no preemptions up to 28, first at 32, the same as v7.
- Shared head: clean to 48, first at 56.
- Repeated: clean to 56, first at 64. In v7 the repeated knee was 56. Its answers there were longer (961 tokens at 56, against 884 here).

KV peak, shared head / unique, where neither preempted: 0.67, 0.61, 0.58, 0.55, 0.59, 0.54 (8 to 28). Repeated / unique: 0.59, 0.55, 0.53, 0.55, 0.50, 0.48.

Cost per million output tokens at $0.444/hour:

- Unique at 32: $0.111
- Repeated at 32 / 48 / 64: $0.087 / $0.063 / $0.052
- Shared head at 32 / 48: $0.088 / $0.064

Latency from the per-request samples:

- First token p50, 8 to 32 at once: unique 215 to 510 ms, repeated 61 to 116 ms, shared head 90 to 203 ms. The tail still has to be prefilled.
- Shared head at 48: first token p99 404 ms, TPOT p99 24.8 ms, end-to-end p95 24.8 s
- Shared head at 64, past its knee: first token p99 5.9 s, TPOT p99 34.3 ms, end-to-end p95 33.4 s, throughput below 56
- Repeated at 64 (3 preemptions): first token p99 210 ms, TPOT p99 25.7 ms

## What it shows

**The lift survives when only the head is shared.** From 8 to 32 at once, shared head plus a unique tail beat unique prompts by 14 to 26%, about the same as the fully repeated prompt (9 to 28%). At 48 it was within 2% of the repeated prompt. A full prompt match is not needed; the shared head carries the lift.

**Its knee is one step earlier.** Each request keeps its own tail. Its answers also ran longer (971 to 995 tokens against 873 to 972 for the repeated prompt). Together these put the shared-head knee at 56, against 64 for the repeated prompt.

**Past the knee it falls off hard.** At 64, the shared-head arm had 43 preemptions over 18 seconds. Throughput fell below its 56 level and the first-token p99 reached 5.9 s. Below the knee, the tails stay flat.

**Unique prompts are reproducible across machines.** Unique tok/s here is within 4% of v7's from 8 to 28 and 5% higher at 32, and the knee is in the same place (clean to 28, first preemptions at 32).

## Limits

- One GPU, one model, one run per level (plus one repeat at 32). The knee is only known to within one step.
- Answer lengths differ by arm and by level even at temperature 0, and they move KV use and the knee.
- The tail is 25 random filler words, about 40 tokens. A real user turn has different text and length.
- Samples are about one second apart. Preemption counts come from the cumulative counter, so they are exact.

## Files

- `report-prefixlift.txt`: the report as printed (md5 02c7c845)
- `prefixlift-files-v8.tgz` (md5 02baf2f2; open with `tar xzf`): every run's JSON from the client, /metrics before and after every run, the per-second `kv-TAG.txt` files, `summary.csv`, both server logs, and the exact client, wrapper and script that ran
