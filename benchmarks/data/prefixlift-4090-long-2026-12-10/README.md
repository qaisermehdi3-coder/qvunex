# Repeated prompt vs unique prompts with long prompts and long answers (RTX 4090)

One run of [`prefixlift.sh`](../../../prefixlift.sh) v2, 10 Dec 2026 (UTC). Same test as [prefixlift-4090-2026-12-08](../prefixlift-4090-2026-12-08/), but with prompts about 4 times longer (about 950 tokens instead of 230) and answers up to 1,000 tokens instead of 256. On one GPU and one vLLM server it runs the same load twice per level: once with a unique prompt per request, once with one prompt repeated for every request. The client is Spheron's public [`benchmark.py` from spheronai/gpu-benchmarks](https://github.com/spheronai/gpu-benchmarks/blob/323d10ae9b291b48a40df8a0ef9730b5418d16a1/benchmark.py), unchanged for the unique runs and with only its `prompt()` function swapped for one fixed prompt in the repeated runs.

Why: the 8 Dec run found a 12 to 14% lift at 32 requests at once with short prompts, and said longer prompts would most likely show more. This measures it.

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB (stock), driver 595.91.07 (vast.ai, machine m:152552, listed in Sweden), AMD EPYC 7443, $0.46/hour
- vLLM 0.27.1 (official image), prefix caching on (vLLM's default; the server log confirms `enable_prefix_caching=True`)
- Model: `unsloth/Meta-Llama-3.1-8B-Instruct`, an ungated copy of Llama-3.1-8B-Instruct, BF16
- Flags: `--max-model-len 4096`, everything else default. KV cache 44,128 tokens
- Client: spheronai/gpu-benchmarks `benchmark.py` at commit 323d10a (md5 8d90eac7): `--input-words 880 --max-tokens 1000`, temperature 0, streaming, 4 warm-up requests excluded per level
- Levels 1, 4, 8, 16, 32 requests at once; 16 requests per level up to 8, then 2 x the level (32 and 64). At each level the unique run went first, then the repeated run. At 32 both were run again in the other order
- Script `prefixlift.sh` md5 bdeb17a0, started with `PL_WORDS=880 PL_MAXTOK=1000`

Prompts came out at 950 to 952 tokens each. Answers averaged 924 to 952 tokens in the unique runs and 906 to 1,000 in the repeated ones (temperature 0, so the repeated runs mostly give the same answer). 0 errors in every run.

## Results

Output tokens per second, unique / repeated, and the median time to first token:

- 1 at once: 59.1 / 59.3 tok/s (+0.3%). First token 106.5 / 29.5 ms
- 4 at once: 215.4 / 223.3 (+3.7%). First token 131.0 / 53.7 ms
- 8 at once: 389.7 / 441.8 (+13.4%). First token 304.0 / 60.4 ms
- 16 at once: 693.4 / 824.8 (+19.0%). First token 379.2 / 80.2 ms
- 32 at once: 916.7 / 1,408.3 (+53.6%). First token 1,030.1 / 99.4 ms (10.4x)
- 32 again, other order: 857.3 / 1,345.3 (+56.9%). First token 1,377.8 / 103.3 ms (13.3x)

Preemptions (`vllm:num_preemptions_total`, saved before and after every run): 0 everywhere except the unique runs at 32, which had 18 and 21. The repeated runs at 32 had 0.

Prefix cache hits from vLLM's own counters (`vllm:prefix_cache_hits_total` / `queries_total`): 94 to 98% in the repeated runs, 3% in the unique ones (the shared Llama-3.1 chat header; smaller share than on 8 Dec because the prompts are longer).

Run to run at 32: unique 916.7 vs 857.3 (6.5%), repeated 1,408.3 vs 1,345.3 (4.5%). Noisier than the short-prompt run, most likely because of the preemptions in the unique runs.

Cost per million output tokens at $0.46/hour, unique / repeated: $0.139 / $0.091 at 32, $0.149 / $0.095 in the repeat.

## What it shows

**With long prompts the lift at 32 is about 4 times bigger: 54 to 57%, against 12 to 14% with short prompts.** A repeated-prompt test at this shape would report a cost per token about a third lower than unique traffic gets.

**The jump at 32 comes from memory, not only from skipped prefill.** 32 requests of about 1,950 tokens each need about 62,000 tokens of KV cache; this card has 44,128. With unique prompts vLLM ran out and preempted (paused and later recomputed) 18 to 21 requests. With one repeated prompt the 32 requests share the cached prompt blocks, so they fit and nothing was preempted. Up to 16 at once there were no preemptions and the lift (up to 19%) is the skipped prefill alone.

**First token: 3.6x faster at 1 at once, 10 to 13x faster at 32.** At 32 the unique runs' p95 first token was 2.9 to 4.7 s against 0.12 to 0.14 s repeated.

**Decode was slower with unique prompts at 32:** 27.0 / 27.1 ms per output token against 21.9 / 21.8 ms repeated (about 24% more).

## Limits

- One GPU, one model, one run per level (plus one repeat at 32).
- Prompt length set in words by the client; the real token counts are above.
- The memory effect depends on the card's KV cache size: a card with more memory (or a smaller model) would not hit preemption at 32 with this shape, and would most likely show a smaller lift there.
- The `prompt_policy` field inside the repeated runs' JSON files (`s-*.json`) still says "unique UUID prefix": that text is fixed in the client. Those runs did send one prompt; the 94 to 98% cache hits show it.
- The server log has no preemption lines; the counts come from vLLM's `/metrics` counter, saved in the archive.

## Files

- `report-prefixlift.txt`: the report as printed (md5 8522b41b)
- `prefixlift-files.tgz` (md5 8d449ee9; a phone download may name it `.tgz.gz`; open with `tar xzf`): every run's JSON from the client (every request's timings), /metrics before and after every run, the server log, the exact client, wrapper and script that ran
