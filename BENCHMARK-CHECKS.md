# Public GPU benchmark claims, checked

GPU clouds and hosts publish LLM benchmark numbers to sell GPUs. This page lists the ones I have checked: what was claimed, what I found, and how strong the check is. Newest first.

**Re-measured** means I ran their setup (or as close as their page allows) on the same GPU and published every raw file. **Arithmetic** means I only used the numbers on their own page.

Want yours checked? [GPU benchmark check](GPU-BENCHMARK-CHECK.md).

---

**Runpod, "Comparing the 5090 to the 4090 and B200"** (28 Dec 2026, re-priced measurements)
- Claim: the RTX 4090 had the lower cost per response for chatbots.
- Check: my own measured RTX 4090 and RTX 5090 runs (Qwen2.5-7B, vLLM 0.27.1, ~512 in / 256 out), re-priced at Runpod's listed serverless prices ($1.116/h and $1.584/h). The 5090 was cheaper per output token at every load measured; at a p95 answer time of 8 s it was about 2.7x cheaper ($0.146 against $0.387 per 1M), because the 4090 only met that target at 16 requests at once.
- Limits: my GPUs were on vast.ai, not Runpod; Runpod's engine and prompt lengths are not stated. [Corpus](benchmarks/corpus)

**Database Mart, "RTX4090 vLLM Benchmark"** (28 Dec 2026, re-measured)
- Claim: online throughput is lower than offline because vLLM "reduces output tokens if GPU utilization is too high".
- Check: 300 requests at once, 100 in / 600 out, R1-Distill-Qwen-7B, vLLM 0.27.1. All 300 online answers ran the full 600 tokens; online was within 3% of offline. The RTX 4090 served about 4,700 output tok/s, about 40% above their page.
- Limits: their client, request rate and vLLM version are not stated. My first guess (answers ending at the stop token) did not hold. [Data](benchmarks/data/databasemart-4090-2026-12-28)

**CloudRift, RTX 4090 on their GPU benchmarks page** (26 Dec 2026, re-measured)
- Claim: 2,259 tok/s, $0.044 per 1M tokens (400 requests at once).
- Check: their model and flags at 16 to 400 at once. At 400, the first token took 172 s (median) and 375 requests were waiting; at 32 at once the card kept 94% of the throughput with the first token under 2 s (p99), for about 6% more per token. The saturated figure is a fair batch price.
- Limits: vLLM 0.27.1 against their Oct 2025 "latest"; my peak was 13% below theirs. [Data](benchmarks/data/cloudrift-4090-2026-12-26), [issue #1737](https://github.com/cloudrift-ai/emmy/issues/1737)

**io.net / IOG Foundation, llm-inference-benchmarks** (24 Dec 2026, re-measured)
- Claim: high-QPS requests/s and cost per token from 200-prompt runs; 4090s give "4-7x more throughput per dollar" than an H100.
- Check: their exact sample (seed 42, 41,650 input tokens) and client, vLLM 0.8.5, on an RTX 4090. With 1,000 prompts instead of 200, requests/s rose 47% at QPS 32; in the 200-prompt run one 1,075-token answer took 71% of the run.
- Limits: their H100 rows were not re-run. [Data](benchmarks/data/iog-4090-2026-12-24)

**Spheron, gpu-benchmarks** (Dec 2026, re-measured, adopted)
- Claim: published RTX 4090 rows measured by repeating one prompt.
- Check: a repeated prompt read 12 to 14% faster than unique traffic, because of the prefix cache. Spheron replicated it on their own GPU and merged the method into their tool, with credit ([PR #6](https://github.com/spheronai/gpu-benchmarks/pull/6)).

**Akamai, "Benchmarking NVIDIA RTX PRO 6000 Blackwell on Akamai Cloud"** (28 Dec 2026, arithmetic only)
- Claim: "up to 1.63x higher inference throughput than the H100".
- Check: 1.63x is 3,030 TPS (RTX PRO 6000, FP4, Akamai LAX) divided by 1,863 TPS (H100, FP8, NVIDIA LaunchPad): two different environments. Inside LaunchPad, their own table gives the RTX PRO 6000 FP4 1,849 TPS against the H100 FP8 1,863, about 0.99x.
- Limits: not re-run (their setup uses NVIDIA NIM). Only their published numbers were used.
