# FastGPU's own timing script on a missing card: L40S, with vLLM's /metrics

One run of [`fg.sh`](../../../fg.sh), 30 Dec 2026 (10:31 UTC).

[FastGPU](https://fastgpu.co) publishes an open dataset of vLLM serving speeds ([founden-bot/llm-serving-gpu-benchmarks](https://github.com/founden-bot/llm-serving-gpu-benchmarks), CC BY 4.0) for the H100 SXM, RTX PRO 6000, A100 80GB, RTX 5090 and RTX 4090, and invites timings for cards that are missing. The L40S is missing. This run uses their script, `time_serving.py`, unchanged, on their vLLM build, and adds what their script does not record: vLLM's own `/metrics` (requests running, requests waiting, KV cache use, preemptions), read once a second.

## Setup

- GPU: NVIDIA L40S, 46068 MiB, driver 595.91.07, 350 W limit. vast.ai machine m:39564 (host 109790, Taiwan), Intel Xeon Platinum 8558, $0.724/hour
- vLLM 0.36.0rc1.dev845+g22b45754a, image `vllm/vllm-openai:nightly-22b45754ab824e0c46dd482731087a3fb8adef4f` (the build in FastGPU's article), torch 2.14.0+cu132
- Their script (`time_serving.py`, md5 13493c3e, 156 lines), unchanged: `vllm serve --max-model-len 4096 --max-num-seqs 256 --no-enable-prefix-caching`; `vllm bench serve`, random 1,024 in / 512 out, `--ignore-eos`; 5 / 48 / 192 / 512 prompts at 1 / 16 / 64 / 256 at once; one 8-prompt warm-up per model (their script does not keep it)
- Models: Qwen/Qwen3-8B-FP8 and openai/gpt-oss-20b, as in their tables

## Results

Output tokens/s, median / p99 time to first token, what vLLM's `/metrics` showed, cost per 1M output tokens at $0.724/hour:

Qwen3-8B-FP8 (KV cache 237,056 tokens; startup line "Maximum concurrency for 4,096 tokens per request: 57.88x"):
- 1 at once: 77 tok/s, 97 ms / 106 ms, $2.613
- 16 at once: 814 tok/s, 573 ms / 1.5 s, KV peak 10%, 0 preemptions, $0.247
- 64 at once: 1,484 tok/s, 829 ms / 6.2 s, KV peak 41%, 0 preemptions, $0.136
- 256 at once: 1,374 tok/s, 18.2 s / 74.5 s, at most 212 running and 239 waiting, KV peak 100%, 119 preemptions, $0.146

gpt-oss-20b (KV cache 590,332 tokens; startup line 144.12x):
- 1 at once: 154 tok/s, 60 ms / 67 ms, $1.308
- 16 at once: 911 tok/s, 269 ms / 736 ms, KV peak 2%, 0 preemptions, $0.221
- 64 at once: 2,380 tok/s, 366 ms / 2.9 s, KV peak 9%, 0 preemptions, $0.085
- 256 at once: 4,501 tok/s, 1.2 s / 12.8 s, 256 running, KV peak 36%, 0 preemptions, $0.045

All requests completed at every level.

## What it shows

- On the L40S, Qwen3-8B-FP8 hits the KV-cache cliff between 64 and 256 at once: the cache reached 100%, vLLM preempted 119 times, at most 212 requests ran, and throughput fell 7% (1,484 to 1,374 tok/s) while the median first token went from 0.8 s to 18.2 s.
- gpt-oss-20b does not reach it on this card: at 256 at once the cache peaked at 36% with no preemptions. There the limit was `--max-num-seqs 256`, not memory.
- The startup line undercounts how many requests run: it said 57.88x for Qwen3-8B-FP8 (that is 237,056 / 4,096, as if every request used the full 4,096 tokens), and up to 212 ran at once. With 1,024 in and 512 out, a request needs about 1,536 tokens.
- A high "requests waiting" count alone does not mean the cache is full: at 64 at once, up to 51 Qwen3-8B-FP8 requests were waiting while the cache was only 41% used, with no preemptions. The KV-use and preemption counters are the ones that show the cliff.

## What it does not tell you

One GPU, one host, one run per level. The `/metrics` samples are about one second apart. Cost uses vast.ai's price for this machine, not FastGPU's tracked L40S price.

## Files

- `results.jsonl`: their script's output, unchanged (the file their README asks for)
- `report-fg.txt`: the report as printed by the run (the `-8-99` rows are their 8-prompt warm-up, which their script does not keep)
- `fg-files.tgz`: `vllm bench serve` result JSON for every level, `/metrics` samples (`metrics.txt`: unix time, running, waiting, KV use, preemptions), both server logs, their script and ours
