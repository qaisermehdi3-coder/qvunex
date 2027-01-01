# Public GPU benchmark claims, checked

GPU clouds and hosts publish LLM benchmark numbers to sell GPUs. This page lists the ones I have checked: what was claimed, what I found, and how strong the check is. Newest first.

**Re-measured** means I ran their setup (or as close as their page allows) on the same GPU and published every raw file. **Arithmetic** means I only used the numbers on their own page.

Want yours checked? [GPU benchmark check](GPU-BENCHMARK-CHECK.md).

---

**Vultr, "Inference Cookbook: B200 benchmarks, results overview"** (2 Jan 2027, arithmetic only)
- Claim: goodput peaks at 64 requests at once (13.29 req/s) for Nemotron Nano 30B FP8 on B200; the NVFP4 variant is "the most cost-efficient configuration tested" (page updated 11 March 2026).
- Check: the same model at the same load has two first-token times: 206 ms in the latency table and 688 ms in the goodput table (32 at once). The text says TTFT exceeds the 500 ms target "beyond c=64", but the table already shows 688 ms at 32. The 64 row (349 ms) is faster than the 32 row, and the goodput headline rests on it. The page gives no prices, so "most cost-efficient" has no cost behind it.
- Limits: not re-run. Their per-run JSON files are not published, so which table is right cannot be checked from the page.

**Koyeb, "GPU LLM Performance Benchmarks" docs page** (1 Jan 2027, arithmetic only)
- Claim: vLLM tables for Llama 3.1 8B Instruct and DeepSeek-R1 Distill Llama 8B on H200, H100, A100 and L40S (page updated 27 May 2026).
- Check: the two model tables are identical in all 45 rows. H100 at 512x512, batch 32, shows 16.97 s wall-clock: slower than A100 (9.75 s), L40S (16.03 s) and its own 1024x1024 batch-32 run (15.31 s, twice the tokens). 16,384 output tokens / 16.97 s is about 965 tok/s, not the 3,008 listed.
- Limits: not re-run. The page doesn't say how "Throughput" is computed. Koyeb's forum doesn't let new accounts post, so this was not reported there.

**packet.ai, "RTX 5090 Cloud GPU: Pricing and AI Benchmarks 2026"** (29 Dec 2026, arithmetic only, fixed)
- Claim: RTX 5090, 8B at FP16, about 4,800 tok/s at $0.59/hour, listed as $0.044 per 1M tokens; the 5090 "nearly doubles 30B inference throughput over the RTX 4090".
- Check: $0.59 per hour at 4,800 tok/s is about $0.034 per 1M tokens, not $0.044. No 30B number is shown on the page. The tables name "Llama 4 8B" and "Llama 4 13B", while the page's serve example uses Llama-3.1-8B-Instruct.
- Status: fixed (29 Dec 2026). After the report, packet.ai removed the speed and cost tables and the 30B claim; the page now shows only which model sizes fit in memory on each card. In October 2026 they also accepted a cost-table error I reported in another post.
- Limits: not re-run. Only their published numbers were used.

**Runpod, "Comparing the 5090 to the 4090 and B200"** (28 Dec 2026, re-priced measurements)
- Claim: the RTX 4090 had the lower cost per response for chatbots.
- Check: my own measured RTX 4090 and RTX 5090 runs (Qwen2.5-7B, vLLM 0.27.1, ~512 in / 256 out), re-priced at Runpod's listed serverless prices ($1.116/h and $1.584/h). The 5090 was cheaper per output token at every load measured; at a p95 answer time of 8 s it was about 2.7x cheaper ($0.146 against $0.387 per 1M), because the 4090 only met that target at 16 requests at once.
- Limits: my GPUs were on vast.ai, not Runpod; Runpod's engine and prompt lengths are not stated. At the same load the gap is small (about 6% at 16 at once, 4 to 8% at 64), and I have only one 4090 host, so the 2.7x is a fact about that answer-time target, not about the cards (pointed out by a reader on dev.to). [Corpus](benchmarks/corpus)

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
- Also (1 Jan 2027, all tables confirmed live): the same RTX PRO 6000 with the same FP8 profile gave 2,256 TPS on Akamai LAX and 1,040 on LaunchPad (2.2x), so the environment moved the result more than the card did. Inside LaunchPad at 100 at once, the H100 FP8 was 1.8x the RTX FP8. Their "1.32x" FP8 to FP4 on LAX is 3,030 / 2,256 = 1.34x. Posted on LinkedIn, 1 Jan 2027.
- Limits: not re-run (their setup uses NVIDIA NIM). Only their published numbers were used.
