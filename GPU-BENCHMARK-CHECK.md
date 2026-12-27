# GPU benchmark check, for GPU clouds and hosts

You publish LLM benchmark numbers to sell your GPUs. I re-measure them with your own client and settings on the same card, read vLLM's own `/metrics` while it runs, and tell you what the number really means: where the card stops gaining throughput, how long users wait for the first token at each load, what it costs per 1M tokens, and whether the benchmark itself is skewing the result.

Everything is measured, never estimated, and every raw file is published (or kept private if you prefer).

## Recent checks (all public)

- **Spheron** ([spheronai/gpu-benchmarks#5](https://github.com/spheronai/gpu-benchmarks/issues/5)). Their published RTX 4090 rows repeated one prompt, so the prefix cache made them read 12 to 14% faster than real traffic. Spheron replicated it on their own GPU and merged the method into their benchmark tool, with credit ([PR #6](https://github.com/spheronai/gpu-benchmarks/pull/6), merged 23 Dec 2026).
- **io.net / IOG Foundation** ([data](benchmarks/data/iog-4090-2026-12-24)). Their tables run 200 prompts per level. On the same RTX 4090 and server, 1,000 prompts gave +47% requests per second at QPS 32: in the 200-prompt run, one long answer took 71% of the run.
- **CloudRift** ([cloudrift-ai/emmy#1737](https://github.com/cloudrift-ai/emmy/issues/1737), [data](benchmarks/data/cloudrift-4090-2026-12-26)). Their RTX 4090 figure (400 requests at once) is a fair batch price, but users wait about 3 minutes for the first token. At 32 at once the card kept 94% of that throughput with the first token under 2 s for 99% of requests, for about 6% more per token.

## What you get

- Your published benchmark re-run on the same GPU with your client and flags, plus the loads around it
- Per load: output tokens/s, time to first token p50/p99, time per token, cost per 1M tokens at your price, and vLLM's own counts of running and waiting requests, KV cache use and preemptions
- The point where more load stops paying (the knee), and the load that keeps first tokens under your target
- A plain written note, every raw file, and the scripts, so anyone can re-run it

## Terms

$2,500 to $5,000 depending on cards, models and loads (for example your H100, A100 80GB, L40S and RTX 5090). Half upfront, about one week. Published with credit or kept private, your choice.

Contact: qvunexaudit@gmail.com, or open an issue on [qvunex](https://github.com/qaisermehdi3-coder/qvunex/issues).
