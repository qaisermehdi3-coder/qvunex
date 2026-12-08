# Repeated prompt vs unique prompts: how much the prefix cache lifts vLLM numbers (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh), 8 Dec 2026 (UTC). It measures, on one GPU and one vLLM server, the same load twice per level: once with a unique prompt per request, once with one prompt repeated for every request. It uses Spheron's own public client, [`benchmark.py` from spheronai/gpu-benchmarks](https://github.com/spheronai/gpu-benchmarks/blob/323d10ae9b291b48a40df8a0ef9730b5418d16a1/benchmark.py), unchanged for the unique runs and with only its `prompt()` function swapped for one fixed prompt in the repeated runs.

Why: Spheron's `dedicated-endpoints` rows (14 GPUs, 20 to 21 Nov 2026) send the same prompt with every request. Their README and METHODOLOGY say prefix caching "can lift these numbers above what unique traffic sees", but not by how much. This is one measurement of how much.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB (stock), driver 610.57.04 (vast.ai, machine m:28249, listed in Texas), AMD EPYC 7742, $0.458/hour
- vLLM 0.27.1 (official image), prefix caching on (vLLM's default; the server log confirms `enable_prefix_caching=True`)
- Model: `unsloth/Meta-Llama-3.1-8B-Instruct`, an ungated copy of Llama-3.1-8B-Instruct, BF16
- Flags: `--max-model-len 4096`, everything else default. KV cache 44,288 tokens
- Client: spheronai/gpu-benchmarks `benchmark.py` at commit 323d10a (md5 8d90eac7): `--input-words 160 --max-tokens 256`, temperature 0, streaming, 4 warm-up requests excluded per level
- Levels 1, 4, 8, 16, 32 requests at once; 16 requests per level up to 8, then 2 x the level (32 and 64). At each level the unique run went first, then the repeated run. At 32 both were run again in the other order
- Script `prefixlift.sh` md5 f4a00c6e

Prompts came out at 227 to 233 tokens each (Spheron's rows: 220). Every answer was 256 tokens except in the last unique run at 32 (252.4 on average). 0 errors in every run, 0 preemptions.

## Results

Output tokens per second, unique / repeated, and the median time to first token:

- 1 at once: 59.6 / 59.7 tok/s (+0.2%). First token 38.1 / 29.8 ms
- 4 at once: 231.1 / 234.4 (+1.4%). First token 89.3 / 47.4 ms
- 8 at once: 447.6 / 460.7 (+2.9%). First token 168.8 / 57.3 ms
- 16 at once: 843.2 / 897.6 (+6.5%). First token 229.7 / 84.9 ms
- 32 at once: 1,464.9 / 1,642.6 (+12.1%). First token 345.8 / 93.3 ms (3.7x)
- 32 again, other order: 1,442.9 / 1,641.7 (+13.8%). First token 427.5 / 102.4 ms (4.2x)

Prefix cache hits from vLLM's own counters (`vllm:prefix_cache_hits_total` / `queries_total`, saved before and after every run): 92 to 97% in the repeated runs, 11 to 14% in the unique ones. The unique runs still hit about 12% because every Llama-3.1 chat prompt starts with the same built-in system header; vLLM reuses that part.

Run to run at 32: unique 1,464.9 vs 1,442.9 (1.5%), repeated 1,642.6 vs 1,641.7 (0.05%).

## What it shows

**The lift grows with load.** Under 3% up to 8 requests at once, 6.5% at 16, 12 to 14% at 32. Spheron's headline table is at 32 requests at once, so on this setup a repeated-prompt number at 32 reads about 12 to 14% above unique traffic.

**First token is where it shows most.** With the prompt cached, the first token came 1.3x faster at 1 at once and 3.7 to 4.2x faster at 32.

**Decode got faster too, at high load.** The time per output token was 7% lower at 32 (19.1 vs 20.5 ms). Likely reason: with the prompt cached there is almost no prefill work mixed into the decode steps. That is a reading, not tested here.

## Next to Spheron's own 4090 rows

Spheron's rows 238 to 242 (same model, RTX 4090, vLLM "managed default", same prompt, 220 in / 256 out, 21 Nov 2026): 53.1, 205.3, 406.8, 792.0, 1,421.7 tok/s at 1, 4, 8, 16, 32.

Our repeated-prompt runs were 12 to 16% higher at every level on this machine. Different host, vLLM version and serving setup, so this does not say their numbers are wrong; it is two machines. It does mean the lift above should be read as a ratio on one machine, not added to their numbers.

## Limits

- One GPU, one model, one run per level (plus one repeat at 32), short windows (9 to 69 s per run).
- Prompt length set in words by the client; the real token counts are above.
- `--max-model-len 4096` was set because Llama-3.1's default context of 131,072 tokens is longer than this card's KV cache (44,288 tokens), which vLLM refuses at start-up.
- The `prompt_policy` field inside the repeated runs' JSON files (`s-*.json`) still says "unique UUID prefix": that text is fixed in the client. Those runs did send one prompt; the 92 to 97% cache hits show it.
- Longer prompts would most likely show a larger lift, since there is more prefill to skip. Not measured here.

## Files

- `report-prefixlift.txt`: the report as printed
- `prefixlift-files.tgz` (a phone download names it `.tgz.gz`; open with `tar xzf`): every run's JSON from the client (every request's timings), /metrics before and after every run, the server log, the exact client, wrapper and script that ran
