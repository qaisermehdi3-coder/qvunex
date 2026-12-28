# Database Mart's RTX 4090 vLLM report, re-run (DeepSeek-R1-Distill-Qwen-7B)

One run of [`dbm.sh`](../../../dbm.sh), 28 Dec 2026 (10:11 UTC).

Database Mart's [RTX 4090 vLLM benchmark](https://www.databasemart.com/blog/vllm-gpu-benchmark-rtx4090) (updated 29 Oct 2026) runs 300 requests, 100 tokens in and 600 out, "offline" and "online". For DeepSeek-R1-Distill-Qwen-7B it reports offline 5.96 req/s and 3,576.69 output tok/s, online 6.21 req/s and 3,344.91 output tok/s. It explains the lower online throughput as "auto-optimization" that "reduces output tokens if GPU utilization is too high".

Their own tables show the online runs made fewer output tokens per request than the offline runs (output tok/s divided by req/s: 600 offline for every model, 432 to 559 online, 22 for gemma-2-9b). The question here: does vLLM shorten answers under load?

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, driver 615.71.09, vast.ai machine m:7913 (host 24953, Washington, US), AMD EPYC 7702, $0.415/hour
- vLLM 0.27.1 (official image). Their vLLM version is not stated
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, 16-bit, `--max-model-len 4096`, everything else default. KV cache 113,920 tokens
- 300 random prompts, 100 in / 600 out, all sent at once (`--request-rate inf`); their request rate is not stated
- One discarded warm-up of 30 prompts. Three runs on the same machine:
  - online without `--ignore-eos` (`vllm bench serve`, answers may stop at the model's stop token)
  - online with `--ignore-eos` (every answer 600 tokens)
  - offline (`vllm bench throughput`, fixed 600-token answers), after stopping the server

## Results

- Online, no `--ignore-eos`: 7.71 req/s, 4,628 output tok/s, 300/300 ok. **All 300 answers were 600 tokens** (none shorter). First token p50 1.77 s
- Online, `--ignore-eos`: 7.86 req/s, 4,713 output tok/s, 300/300 ok, all 600 tokens. First token p50 1.73 s
- Offline: 7.92 req/s, 5,547 total tok/s, about 4,755 output tok/s (600-token answers)

Cost per 1M output tokens at $0.415/hour: $0.025 and $0.024 online.

## What it shows

- Under 300 requests at once, vLLM did not shorten any answer, and online throughput was within about 3% of offline. The online/offline gap on their page, and the shorter online answers in their tables, are not explained by vLLM reducing output under load. They more likely come from how their online run ended answers (prompts or client), which their page does not describe. Not tested here.
- My first guess, that answers ending at the stop token explained it, did not show up with random prompts: the model ran all 600 tokens even without `--ignore-eos`.
- With vLLM 0.27.1 this RTX 4090 served the same model at about 4,700 output tok/s, about 40% above the 3,344.91 online figure on their page (vLLM version and host differ; not tested which matters).

## What it does not tell you

One GPU, one model, one run each, random prompts. Real prompts can end at the stop token sooner. Their exact client and request rate are unknown.

## Files

- `report-dbm.txt`: the report as printed by the run
- `dbm-files.tgz`: result JSON for every run (per-request timings; the generated texts were removed before publishing), client, server and offline logs, the script
