# Cache-off arm: is the lift the repeated prompt or the warm cache? (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh) v3, 11 Dec 2026 (UTC). Same long shape as [prefixlift-4090-long-2026-12-10](../prefixlift-4090-long-2026-12-10/) (about 950 tokens in, up to 1,000 out), plus a third arm suggested by Abdullah Naseer on dev.to: after the unique-prompt runs (u-N) and the repeated-prompt runs with vLLM's prefix cache on (s-N), the server is restarted with `--no-enable-prefix-caching` and one fixed prompt is repeated again at every level (o-N). Comparing o-N with u-N shows what an identical prompt does without the cache; s-N against o-N shows what the cache adds.

The client is Spheron's public [`benchmark.py` from spheronai/gpu-benchmarks](https://github.com/spheronai/gpu-benchmarks/blob/323d10ae9b291b48a40df8a0ef9730b5418d16a1/benchmark.py), unchanged for the unique runs and with only its `prompt()` function swapped for one fixed prompt in the repeated runs.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB (stock), driver 615.71.09 (vast.ai machine m:136736, host 34031, listed in Sweden: the same host and IP as the 10 Dec run but a different machine id and driver), AMD EPYC 7443, $0.453/hour
- vLLM 0.27.1 (official image), `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16), `--max-model-len 4096`, everything else default
- Client: `benchmark.py` at commit 323d10a (md5 8d90eac7), `--input-words 880 --max-tokens 1000`, temperature 0, streaming, 4 warm-up requests excluded per level
- Levels 1, 4, 8, 16, 32; 16 requests per level up to 8, then 2 x the level. Unique run then repeated run at each level, both again at 32 in the other order, then the cache-off arm on a restarted server
- Script `prefixlift.sh` md5 b35ce7bf, started with `PL_WORDS=880 PL_MAXTOK=1000`
- First server: `enable_prefix_caching=True`, KV cache 44,688 tokens. Cache-off server: `enable_prefix_caching=False`, KV cache **51,168 tokens** (see the caveat below)

Prompts were 946 to 953 tokens. 0 errors in every run. Each repeated-prompt run draws its own fixed prompt, so answer lengths differ between runs (803 to 1,000 tokens on average).

## Results

Output tokens per second: unique / repeated with cache / repeated with cache off. Then the lift over unique.

- 1 at once: 59.0 / 59.3 / 59.1. Cache on +0.5%, cache off +0.2%
- 4 at once: 215.2 / 222.4 / 218.7. Cache on +3.3%, cache off +1.6%
- 8 at once: 390.1 / 433.1 / 394.1. Cache on +11.0%, cache off +1.0%
- 16 at once: 702.0 / 786.0 / 736.7. Cache on +12.0%, cache off +4.9%
- 32 at once: 885.8 / 1,359.3 / 995.0. Cache on +53.5%, cache off +12.3%
- 32 again, other order (cache on only): unique 878.5 / repeated 1,447.2, +64.7%

Preemptions (`vllm:num_preemptions_total`, before and after every run): unique 0 up to 16, then **20 and 20** at 32. Repeated with cache 0 everywhere. Repeated with cache off 0 up to 16, then **7** at 32.

Median time to first token: unique 113 ms at 1 at once and 1,283 / 1,289 ms at 32. Repeated with cache 34 ms and 109 / 91 ms. Repeated with cache off **108 ms** and **692 ms**.

Prefix cache hits: 3% unique, 94 to 98% repeated with cache, none with the cache off (counted as n/a, not 0).

Cost per million output tokens at 32 at once, $0.453/hour: unique $0.142 / $0.143, cache off $0.126, cache on $0.093 / $0.087.

## What it shows

**The first-token gain is all cache.** With the cache off, a repeated prompt's first token at 1 at once took 108 ms, the same as a unique prompt (113 ms). With the cache on it took 34 ms.

**Up to 8 at once, an identical prompt without the cache is the same as unique traffic** (+0.2 to +1.6%). The 11% at 8 at once with the cache on comes from the cache.

**At 32 at once most of the lift is the cache, but not all of it can be split cleanly.** Cache off was +12.3% over unique with 7 preemptions; cache on was +54 to +65% with 0. The cache-off server, however, had 14.5% more KV cache (51,168 vs 44,688 tokens), which by itself means fewer preemptions. So the +12.3% at 32 is an upper bound on what an identical prompt does without the cache on this card, not a clean measurement of it.

## The caveat, and a finding of its own

The two servers had the same model, flags (apart from the prefix-cache switch) and GPU, but different KV cache sizes. vLLM's own start-up log shows why the numbers differ: the first start compiled the model (`torch.compile took 14.11 s`) and measured a peak activation of 1.0 GiB; the restart loaded the saved compilation (`Directly load AOT compilation`, 0.14 s) and measured 0.21 GiB. The memory left for the KV cache went from 5.46 GiB to 6.25 GiB, the 0.79 GiB difference.

So on this setup, **the restarted server, which found its compilation already cached, got 14.5% more KV cache**, enough to change how often it preempts at high load. Both the restart and the prefix-cache switch changed between the two servers, so this run cannot prove which one moved the profiler's number; the log points at the compile cache. A benchmark that restarts its server between arms should record the KV cache size of every start.

## Next to the 10 Dec run

Different machine on the same host. Unique at 32: 916.7 / 857.3 then, 885.8 / 878.5 now. Repeated at 32: 1,408.3 / 1,345.3 then, 1,359.3 / 1,447.2 now. Preemptions in the unique runs at 32: 18 / 21 then, 20 / 20 now. The 54 to 57% lift then and 54 to 65% now are the same finding.

## Limits

- One GPU, one model, one run per level; the cache-off arm has no repeat at 32.
- KV cache usage during the runs was not recorded: the script saves /metrics only before and after each run, and the KV gauge is back near zero by then. Peak usage per level would need sampling during the run.
- The cache-off arm ran after the other arms, on a restarted server, with a larger KV cache (above).

## Files

- `report-prefixlift.txt`: the report as printed (md5 87e14579)
- `prefixlift-files-cacheoff.tgz` (md5 09ad80fb; open with `tar xzf`): every run's JSON from the client, /metrics before and after every run, both server logs (`server.log`, `server-cacheoff.log`), the exact client, wrapper and script that ran
