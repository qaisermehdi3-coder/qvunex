# KV cache use, second by second: when does vLLM run out? (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh) v6, 13 Dec 2026 IST (12 Dec 19:17 UTC). Same long shape and same machine as [prefixlift-4090-cacheoff-2026-12-11](../prefixlift-4090-cacheoff-2026-12-11/): unique prompts (u-N), one prompt repeated with vLLM's prefix cache on (s-N), and the same after a restart with `--no-enable-prefix-caching` (o-N).

New in this run, both asked for by Abdullah Naseer on dev.to: during every run the script reads `/metrics` once a second and keeps `vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_requests_waiting` and `vllm:num_preemptions_total` (the `kv-TAG.txt` files in the archive). The report gives KV use as peak / p95 / median / mean and the share of samples at 90% or more, counted only while a request was running.

The client is Spheron's public [`benchmark.py` from spheronai/gpu-benchmarks](https://github.com/spheronai/gpu-benchmarks/blob/323d10ae9b291b48a40df8a0ef9730b5418d16a1/benchmark.py), unchanged for the unique runs and with only its `prompt()` function swapped for one fixed prompt in the repeated runs.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB (stock), driver 615.71.09, vast.ai machine m:136736 (host 34031, listed in Sweden, the same machine as the 11 Dec run), AMD EPYC 7443 (48 threads), $0.447/hour
- vLLM 0.27.1 (official image), `unsloth/Meta-Llama-3.1-8B-Instruct` (BF16), `--max-model-len 4096`, everything else default
- Client: `benchmark.py` at commit 323d10a (md5 8d90eac7), `--input-words 880 --max-tokens 1000`, temperature 0, streaming, 4 warm-up requests excluded per level
- Levels 1, 4, 8, 16, 32; 16 requests per level up to 8, then 2 x the level. Unique then repeated at each level, both again at 32 in the other order, then the cache-off arm on a restarted server
- Script `prefixlift.sh` md5 23037c98, started with `PL_WORDS=880 PL_MAXTOK=1000`
- First server: `enable_prefix_caching=True`, KV cache 44,688 tokens. Cache-off server: KV cache 51,168 tokens (see "The restart" below)

Prompts were 947 to 953 tokens. 0 errors in every run.

## Results

Output tokens per second: unique / repeated with cache / repeated with cache off.

- 1 at once: 59.1 / 59.3 / 59.0
- 4 at once: 212.5 / 228.2 / 214.7
- 8 at once: 398.7 / 422.0 / 414.2
- 16 at once: 693.3 / 769.4 / 679.5
- 32 at once: 933.7 / 1,435.7 / 949.0. Cache on +53.8% over unique, cache off +1.6%
- 32 again, other order (cache on only): unique 892.4 / repeated 1,410.2, +58.0%

KV cache use at 32 at once (per-second samples while requests ran):

- Unique: peak 100% / p95 99% / median 85% / mean 62%, 39% of samples at 90%+ (repeat: peak 100%, median 82%, 41% at 90%+)
- Repeated, cache on: peak 58% / p95 53% / median 26% / mean 27%, 0% at 90%+ (repeat: peak 63%, 0% at 90%+)
- Repeated, cache off: peak 100% / p95 100% / median 75% / mean 59%, 30% at 90%+

Below 32, no run reached 90% (highest peak: unique at 16, 59%).

Preemptions (`vllm:num_preemptions_total`): unique 0 up to 16, then **17 and 19** at 32. Repeated with cache 0 everywhere. Repeated with cache off 0 up to 16, then **13** at 32.

Cost per million output tokens at 32 at once, $0.447/hour: unique $0.133 / $0.139, cache off $0.131, cache on $0.087 / $0.088.

## Does the per-second file catch the preemptions?

Yes, in every run. `kvpattern.py` (in this folder) reads each `kv-TAG.txt` and counts the seconds in which the preemption counter went up. Its total is compared with the counter read before and after the run:

- u-32: counter before/after 17, per-second file 17, in 17 separate seconds. 13 of those seconds also had running down and waiting up
- u-32b: counter 19, per-second file 19, in 17 seconds. 12 of those had running down and waiting up
- o-32: counter 13, per-second file 13, in 13 seconds. 11 of those had running down and waiting up
- every other run: 0 and 0

In the remaining seconds (4, 5 and 2) running did not drop or waiting did not rise, most likely because other requests finished or were admitted within the same second; one-second samples cannot separate those. The KV value read in a preemption second was 93 to 100% in the unique runs and 71 to 100% in the cache-off run; it is read after the preemption, which frees blocks, so it can be lower than the level that triggered it.

## What it shows

**Unique prompts at 32 run the KV cache full.** In more than a third of the seconds it was at 90% or above, and that is where all the preemptions happened. At 16 the peak was 59%, with no preemptions.

**The same prompt repeated, with the cache off, fills it just the same.** Cache off at 32: peak 100%, 30% of samples at 90%+, 13 preemptions, and only +1.6% over unique, even though this server had 14.5% more KV cache. With the cache on, the identical prompt's blocks are shared: peak 58%, 0% at 90%+, 0 preemptions, +54% over unique. So the lift at 32 comes from the prefix cache sharing KV blocks, not from the prompt being identical.

**This changes the 11 Dec result.** There the cache-off arm at 32 was +12.3% over unique with 7 preemptions, reported then as an upper bound. Here it is +1.6% with 13. The cache-on lift (54 to 65% then, 54 to 58% now) holds.

## The restart, again

As on 11 Dec, the first start compiled the model (`torch.compile took 14.15 s`, peak activation 1.0 GiB, 5.46 GiB for the KV cache) and the restart loaded the saved compilation (0.16 s, peak activation 0.21 GiB, 6.25 GiB), giving 51,168 instead of 44,688 tokens (+14.5%). vLLM tracks this as [issue #54122](https://github.com/vllm-project/vllm/issues/54122) ("Cold AOT compilation is charged as peak activation memory, shrinking KV cache until restart"). Any benchmark that restarts its server between arms should record the KV cache size of every start.

## Next to the earlier runs on this host

Unique at 32: 916.7 / 857.3 (10 Dec), 885.8 / 878.5 (11 Dec), 933.7 / 892.4 now. Repeated at 32: 1,408.3 / 1,345.3, 1,359.3 / 1,447.2, 1,435.7 / 1,410.2. Preemptions in the unique runs at 32: 18 / 21, 20 / 20, 17 / 19.

## Limits

- One GPU, one model, one run per level (plus one repeat at 32); the cache-off arm has no repeat.
- Samples are about one second apart; a KV peak between two samples is missed. The preemption counter is cumulative, so a preemption between samples is still counted.
- The cache-off arm ran after the other arms, on a restarted server, with a larger KV cache (above).
- `kvpattern.py` was written for this run; before it, it had only been checked on made-up files.

## Files

- `report-prefixlift.txt`: the report as printed (md5 cb110e96)
- `prefixlift-files-v6.tgz` (md5 de44a09e; open with `tar xzf`): every run's JSON from the client, /metrics before and after every run, the per-second `kv-TAG.txt` files, both server logs, the exact client, wrapper and script that ran
- `kvpattern.py`: reads the `kv-TAG.txt` files and prints the preemption seconds per run (`python3 kvpattern.py FOLDER`)
