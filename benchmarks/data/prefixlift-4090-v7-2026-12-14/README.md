# Where does vLLM start preempting? Unique vs repeated prompt, one KV pool (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh) v7, 14 Dec 2026 IST (13 Dec 20:25 UTC). It has the same long shape as [v6](../prefixlift-4090-v6-2026-12-13/), with three arms: unique prompts (u-N), one prompt repeated with vLLM's prefix cache on (s-N), and the same prompt after a restart with `--no-enable-prefix-caching` (o-N).

New in v7:

- **One warm restart before anything is measured.** In v6 the cache-off arm ran on a bigger KV pool than the other two (51,168 vs 44,688 tokens, vLLM [#54122](https://github.com/vllm-project/vllm/issues/54122)). Here the server is started once to compile, stopped and started again, and every arm runs on the same 50,928-token pool.
- **A level sweep per arm, to find the knee**, the level where preemptions start. Unique and cache-off: 8, 12, 16, 20, 24, 28, 32. Cache on: the same plus 48, 56, 64. The sweep was suggested by Jax Sinclair on dev.to, who published his predictions before the run.
- **A summary at the end** from the per-second files: KV peak in tokens, preemptions and the knee per arm (`summary.csv` in the archive).

The client is Spheron's public [`benchmark.py`](https://github.com/spheronai/gpu-benchmarks/blob/323d10ae9b291b48a40df8a0ef9730b5418d16a1/benchmark.py), unchanged for the unique runs and with only `prompt()` swapped for one fixed prompt in the repeated runs.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, driver 620.70.06, vast.ai machine m:48093 (host 34031, listed in Sweden: same host as v6, different machine), AMD EPYC 7443 (48 threads), $0.442/hour
- vLLM 0.27.1 (official image), `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16), `--max-model-len 4096`, everything else default
- Client: `benchmark.py` at 323d10a (md5 8d90eac7), `--input-words 880 --max-tokens 1000`, temperature 0, streaming, 4 warm-up requests excluded per level, 16 requests per level up to 8, then 2 x the level
- Script `prefixlift.sh` md5 54251a84, started with `PL_WORDS=880 PL_MAXTOK=1000`
- First start (not measured): torch.compile 14.59 s, 5.43 GiB for KV, 44,448 tokens. Warm restart: 0.14 s, 6.22 GiB, **50,928 tokens**. The cache-off server: also 50,928

Prompts were 948 to 956 tokens. 0 errors in every run.

## Results

Output tokens per second, unique / cache on / cache off, with preemptions in brackets when not 0:

- 8: 388.2 / 396.9 / 388.2
- 12: 528.1 / 644.1 / 536.5
- 16: 692.9 / 737.5 / 735.3
- 20: 803.6 / 927.2 / 775.9
- 24: 934.6 / 1,137.2 / 932.9
- 28: 1,028.6 / 1,258.2 / 1,035.1 (cache off: 2)
- 32: 1,054.7 (2) / 1,417.1 / 1,078.5 (7)
- 32 again, other order: unique 1,114.9 (7) / cache on 1,428.3
- Cache on only: 48: 1,868.7. 56: 2,142.6 (1). 64: 2,340.4 (59)

Cache on over unique: +2.2%, +22.0%, +6.4%, +15.4%, +21.7%, +22.3%, +34.4% (repeat +28.1%). Cache off over unique: between -3.4% and +6.1% at every level.

KV peak in tokens (per-second samples while requests ran):

- Unique: 13,972 / 20,278 / 26,328 / 33,435 / 41,197 / 47,583 / 50,880
- Cache on: 6,850 / 12,660 / 13,236 / 18,422 / 22,071 / 26,040 / 32,186, then 42,077 at 48, 49,424 at 56, 50,912 at 64
- Cache off: 13,700 / 20,550 / 30,554 / 34,539 / 43,710 / 50,896 / 50,880

**Knees:**

- Unique: no preemptions up to 28, first at 32.
- Cache off: no preemptions up to 24, first at 28.
- Cache on: no preemptions up to 48, 1 at 56, 59 at 64.

Cost per million output tokens at $0.442/hour: unique at 32 $0.116 (repeat $0.110), cache off at 32 $0.114, cache on at 32 $0.087, at 48 $0.066, at 64 $0.053.

Latency from the per-request samples (p99 is close to the slowest request at these counts):

- Unique at 32: first token p99 2.8 s, TPOT p99 28.5 ms, end-to-end p95 29.2 s
- Cache on at 32: first token p99 124 ms, TPOT p99 22.0 ms, end-to-end p95 22.1 s
- Cache on at 48 / 56 / 64: first token p99 154 / 158 / 195 ms, TPOT p99 24.0 / 25.1 / 26.4 ms, end-to-end p95 24.1 / 25.3 / 25.9 s

## What it shows

**The same pool moves the numbers.** On v6's smaller pool, unique at 32 had 17 to 19 preemptions and cache on was +54% to +58%. On one 50,928-token pool, unique at 32 had 2 to 7 and cache on is +28% to +34%. Much of the v6 gap at 32 was preemption, and preemption depends on pool size.

**There is a lift below the knee too.** At 24 and 28, neither arm preempted, and cache on was still about +22%. First-token p50 there is 85 to 97 ms with cache on and 400 to 460 ms without.

**Cache off behaves like unique prompts.** Throughput is within a few percent of unique at every level, KV peaks are close, and the knee is in the same place (28 against 32). The cache-on saving comes from shared blocks, not from the prompt being identical.

**The cache-on knee is higher, but not 2x.** Jax's block-sharing model, written before the run, predicted the cache-on knee at about 2.0x the unique knee. Measured: unique between 28 and 32, cache on between 48 and 56, so between 1.5x and 2.0x, or about 1.75x if each knee sits mid-step.

His model gets the KV ratio per level close once each arm's own answer length is used: measured 0.49 / 0.62 / 0.50 / 0.55 / 0.54 / 0.55 at 8 to 28, against 0.51 / 0.59 / 0.48 / 0.50 / 0.51 / 0.52. Two things it does not hold:

- **The ratio does not fall smoothly with load.** It moves with answer length: at 12, every cache-on answer hit the 1,000-token limit.
- **The share of requests at full length at the peak differs by arm.** From 12 to 28, cache-on peaks reach 0.93 to 0.98 of the full-length total, unique 0.88 to 0.92, so a shared factor does not cancel.

**Preemptions come in bursts.** Cache on at 64 had 59 preemptions in only 6 of its 66 seconds. The server log at default settings does not name the preempted requests, so distinct victims cannot be counted from this run.

## Limits

- One GPU, one model, one run per level (plus one repeat at 32).
- The knee is only known to within one step (4 below 32, 8 above).
- Answer lengths vary by arm and level even at temperature 0, and they move KV use and the ratios above.
- Samples are about one second apart. Preemption counts come from the cumulative counter, so they are exact. The KV peak can miss a spike between samples, so the 90%+ shares belong to 1-second sampling.
- This machine is not the v6 machine (same host and CPU model, different driver), so compare v6 and v7 through ratios, not absolute tok/s.

## Files

- `report-prefixlift.txt`: the report as printed (md5 8859134b)
- `prefixlift-files-v7.tgz` (md5 dc17cb26; open with `tar xzf`): every run's JSON from the client, /metrics before and after every run, the per-second `kv-TAG.txt` files, `summary.csv`, the three server logs, and the exact client and script that ran
