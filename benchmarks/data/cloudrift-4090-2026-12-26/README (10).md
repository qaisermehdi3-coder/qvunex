# CloudRift's RTX 4090 number, measured at five loads (Qwen3-Coder-30B-A3B AWQ)

One run of [`cr.sh`](../../../cr.sh), 26 Dec 2026 (10:10 UTC).

CloudRift's [GPU benchmarks page](https://www.cloudrift.ai/gpu-benchmarks) lists one RTX 4090 serving Qwen3-Coder-30B-A3B-Instruct-AWQ at 2,259 output tokens/s, $0.044 per 1M tokens at $0.36/hour. Their [method](https://www.cloudrift.ai/blog/benchmarking-rtx-gpus-for-llm-inference) (Oct 2025): `vllm bench serve`, random 1,000 in / 1,000 out, `--ignore-eos`, 1,200 requests, 400 at once, `--max-model-len 8192`, `--kv-cache-dtype fp8`; one raw output on the page shows a mean time to first token of about 158 s.

The question: what do tokens/s and cost per 1M look like at loads where the first token comes back in seconds?

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, driver 615.71.09, vast.ai machine m:38546 (host 34031, Sweden), AMD Ryzen 5 7600 (12 threads), $0.447/hour
- vLLM 0.27.1 (official image). CloudRift used `vllm-openai:latest` in Oct 2025, so absolute numbers can differ
- Model `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ` (the one in CloudRift's own recipe), served with their flags `--max-model-len 8192 --kv-cache-dtype fp8`, everything else default. KV cache: **61,152 tokens**
- Client: `vllm bench serve`, random 1,000 in / 1,000 out, `--ignore-eos`, seed 0. 16, 32, 64 and 128 at once with 3 x level requests (at least 64), then 400 at once with 1,200 requests (theirs). One discarded warm-up. vLLM's `/metrics` read about once a second

## Results

Output tokens/s, first token p50 / p99, cost per 1M output tokens at CloudRift's $0.36/hour:

- 16 at once: 1,453 tok/s, 283 ms / 720 ms, $0.069. Nothing waiting, 0 preemptions, KV peak 52%
- 32 at once: 1,854 tok/s, 439 ms / 1.7 s, $0.054. Up to 18 waiting, 6 preemptions, KV peak 100%
- 64 at once: 1,912 tok/s, 3.2 s / 22.1 s, $0.052. Up to 54 waiting, 119 preemptions
- 128 at once: 1,959 tok/s, 40.8 s / 47.1 s, $0.051. Up to 114 waiting, 268 preemptions
- 400 at once: 1,971 tok/s, 171.9 s / 185.0 s, $0.051. At most 57 running, up to 375 waiting, 854 preemptions

All requests completed at every level. Time per output token p50: 10.7 ms at 16, 16.3 ms at 32, 20.0 ms from 64 up.

## What it shows

- At 32 at once, the card gave 94% of the 400-at-once throughput (1,854 against 1,971 tok/s) with the first token within 1.7 s for 99% of requests. Cost per token was about 6% higher ($0.054 against $0.051 at $0.36/hour).
- From 64 to 400 at once, throughput rose 3% while the median wait for the first token went from 3.2 s to 172 s. The KV cache holds about 61,000 tokens, so only about 30 full-length requests fit at once; above that, requests wait in vLLM's queue or are preempted. The roughly 158 s mean first-token wait on CloudRift's page is in line with this.
- So the saturated figure is a fair price per token for batch work. For interactive use, about 32 at once gets nearly the same price with first tokens in under 2 s.
- This run reached 1,971 tok/s at 400 at once, 13% below CloudRift's 2,259. Likely causes are the vLLM version and the host; not tested.

## What it does not tell you

One GPU, one run per level, random prompts (no prefix reuse). The `/metrics` samples are about one second apart, so short peaks can be missed.

## Files

- `report-cr.txt`: the report as printed by the run
- `cr-files.tgz`: the result JSON from `vllm bench serve` for every level, `/metrics` samples (`m-c*.txt`: unix time, running, waiting, KV use, preemptions), client and server logs, the script
