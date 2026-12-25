# IOG llm-inference-benchmarks: GPU limit or run length? (RTX 4090)

One run of [`iog3.sh`](../../../iog3.sh), 24 Dec 2026 (17:21 UTC), against [IOG-Foundation/llm-inference-benchmarks](https://github.com/IOG-Foundation/llm-inference-benchmarks) at commit 4990a80 (io.net). Their scripts, their parameters, their vLLM version. Nothing of theirs was edited.

The question: their tables run 200 ShareGPT prompts per QPS level. Is requests/s at the higher levels set by the GPU, or by how long the slowest request in a 200-prompt run takes?

## Setup

- GPU: NVIDIA GeForce RTX 4090, 24564 MiB, driver 610.57.04, vast.ai machine m:12492 (Texas, US), AMD EPYC 7642, $0.46/hour
- vLLM 0.8.5 (their version), installed in a separate venv with torch 2.6.0 and transformers 4.51.1 (their pins), because the instance image had vLLM 0.27.1
- Model `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, served with their flags: `--disable-log-requests --dtype float16 --tensor-parallel-size 1`. KV cache 592,752 tokens
- Client: their `scripts/benchmarks/benchmark_serving.py` with the parameters of their `run_benchmark.sh`: ShareGPT, `--seed 42`, `--goodput ttft:2000`, Poisson arrivals, no max concurrency. Added only `--save-detailed` (per-request timings) and the prompt count
- One discarded warm-up of 50 prompts. `/metrics` read about once a second during each run

## Check: same prompts as theirs

Their sample was rebuilt with their own `benchmark_dataset.py` and seed 42: **41,650 input tokens, the same total their Qwen-tokenizer result files report.** The output lengths it asks for (max_tokens) add up to 43,984; their runs generated 43,3xx to 43,6xx.

The longest outputs asked in the 200 prompts: **1,075**, 799, 791, 776, 773 tokens. Median 144.

## Results: same GPU, same server, only the prompt count changes

- 200 prompts, QPS 32: 10.3 s, **19.33 req/s**, 8,188 tok/s total, TTFT p99 57 ms. Longest request 7.4 s (1,075 output tokens) = 71% of the run; arrivals end about 6.2 s in
- 1000 prompts, QPS 32: 35.2 s, **28.39 req/s**, 11,962 tok/s total, TTFT p99 73 ms. Longest request 13.4 s (1,567 output tokens) = 38% of the run
- 200 prompts, QPS 16: 15.6 s, **12.86 req/s**, 5,447 tok/s total, TTFT p99 27 ms. Longest request 6.7 s = 43% of the run
- 1000 prompts, QPS 16: 64.5 s, **15.50 req/s**, 6,531 tok/s total, TTFT p99 31 ms. Longest request 9.8 s = 15% of the run

All requests completed. 0 preemptions, KV use peak 2 to 4%.

At QPS 32, the longer run gives +47% requests/s and +46% tokens/s on the same card. Cost per 1M tokens (their formula: price / total tokens per second, input and output counted) falls from $0.016 to $0.011 at $0.46/hour, or $0.008 to $0.006 at their $0.25/hour.

During the 200-prompt QPS 32 run the running count peaked at 65 and then drained (47, 23, 6, 4 in the last seconds), while the last requests finished.

## Their H100 rows, from their own files

Arithmetic only, not a re-run. For each 1 x H100 row with the same tokenizer: how long would the 1,075-token request need on its own, at that run's median TTFT and TPOT? For example, 14B at QPS 16: the run took 27.7 s, the last arrival is about 12.5 s in, and the longest request alone needs about 23.7 s. The full list is in `report-iog.txt`.

This estimate is rough under load: at QPS 32 it comes out longer than the run itself (33.9 s against 26.7 s for 14B), because the median TPOT of a busy run is slower than the tail of one request decoding nearly alone.

## What this does and does not tell you

- With 200 prompts, a large part of each high-QPS run is spent waiting for a few long answers, so requests/s and cost per token at those levels are partly set by the test length. On this card, 1000 prompts gave +47% requests/s at QPS 32.
- One GPU, one small model, one run per cell. Their H100 rows were not re-run here. Whether the H100 plateau they describe (about 7.8 req/s at QPS 16 to 32 for 14B) moves with a longer run needs a run on an H100.
- The report line "last N s of the run had 2 or fewer requests running" is wrong and should be ignored: sampling once a second is too coarse for it. The raw counts in the `m-*.txt` files are fine.
- requests/s = completed / duration, as their script defines it.

## Files

- `report-iog.txt`: the report as printed by the run
- `iog-files.tgz`: everything from the run folder: per-request JSON for every run (`--save-detailed`; the generated texts were removed before publishing), `/metrics` samples (`m-*.txt`: unix time, running, waiting, KV use, preemptions), client and server logs, the sample check (`sample.py`, `sample.json`) and the three script versions. iog.sh and iog2.sh did not complete: the first ran on the image's vLLM 0.27.1 and broke its packages, and the second stopped on a version check bug. iog3.sh produced every number above.
