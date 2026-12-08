# Three more cards on the served-runs corpus: RTX 4090, L40S, H100 PCIe

Three runs of [`planb.sh`](../../../planb.sh), 8 Dec 2026 (UTC), one card per machine, one after the other. Same model, prompts, load levels and vLLM version as the [RTX 3090](../planb-3090-2026-10-27), [A100](../planb-a100-2026-10-29), [RTX 5090](../planb-5090-2026-11-07) and [H100 SXM](../planb-h100-2026-11-07) runs, so all seven cards can be compared on the [site](https://qaisermehdi3-coder.github.io/qvunex/) and with [`cheapest.py`](../../corpus/cheapest.py).

## Setup

- RTX 4090: NVIDIA GeForce RTX 4090, 24564 MiB, driver 610.57.04 (vast.ai, machine m:28249, listed in Texas), AMD EPYC 7742, $0.458/hour. Run 11:14 UTC
- L40S: NVIDIA L40S, 49140 MiB, driver 595.91.07 (vast.ai, machine m:151852, listed in Quebec), Intel Xeon Gold 6438M, $0.777/hour. Run 16:03 UTC
- H100 PCIe: NVIDIA H100 PCIe, 81559 MiB, driver 620.70.06 (vast.ai, machine m:149333, listed in South Africa), AMD EPYC 7713, $2.353/hour. Run 16:32 UTC
- vLLM 0.27.1 (official image), default flags
- Model: `Qwen/Qwen2.5-7B-Instruct`
- Load: prompt about 512 tokens, answer 256 tokens (`ignore_eos`), 1, 4, 16, 64 and 256 requests at once, 60 s each
- Meter: `qvunex_single.py` md5 5b49a0fa; script `planb.sh` md5 84a359aa (the same on all three)

## Results

**RTX 4090.** Start-up 96.7 s (download of 116 s not counted). KV cache 5.06 GiB = 94,688 tokens.

- 1 at once: 60 output tokens/s, p50 4.10 s / p95 5.23 s, $2.109 per 1M output tokens
- 4 at once: 232 tokens/s, p50 4.32 / p95 4.70 s, $0.549
- 16 at once: 800 tokens/s, p50 5.00 / p95 5.42 s, $0.159
- 64 at once: 1,959 tokens/s, p50 8.12 / p95 9.95 s, $0.065
- 256 at once: 2,284 tokens/s, p50 27.31 / p95 34.39 s, first token 12.07 s, $0.056

**L40S.** Start-up 81.9 s (download of 53 s not counted). KV cache 26.98 GiB = 505,200 tokens.

- 1 at once: 54 tokens/s, p50 4.61 / p95 5.49 s, $4.012
- 4 at once: 209 tokens/s, p50 4.79 / p95 5.16 s, $1.033
- 16 at once: 744 tokens/s, p50 5.37 / p95 5.78 s, $0.290
- 64 at once: 1,790 tokens/s, p50 8.44 / p95 10.06 s, $0.121
- 256 at once: 2,986 tokens/s, p50 21.82 / p95 30.28 s, first token 2.38 s, $0.072

**H100 PCIe.** Start-up 96.3 s (download of 111 s not counted). KV cache 55.59 GiB = 1,040,864 tokens.

- 1 at once: 104 tokens/s, p50 2.38 / p95 2.39 s, $6.258
- 4 at once: 411 tokens/s, p50 2.45 / p95 2.46 s, $1.591
- 16 at once: 1,416 tokens/s, p50 2.83 / p95 2.88 s, $0.462
- 64 at once: 3,605 tokens/s, p50 4.47 / p95 4.74 s, $0.181
- 256 at once: 5,336 tokens/s, p50 11.87 / p95 15.01 s, first token 1.69 s, $0.122

0 errors at every level on all three. Meter vs vLLM's own counters: +0 on requests, prompt tokens and output tokens, every level, every card.

## What changed in the comparison

From `cheapest.py` on all seven cards, each at its lowest measured price:

- p95 under 2 s: still only the H100 SXM. The H100 PCIe was not fast enough at 16 at once (p95 2.88 s).
- p95 under 3 s: H100 SXM $0.162; RTX 5090 $0.382; H100 PCIe $0.462; A100 $0.803.
- p95 under 6 s: RTX 5090 $0.048; RTX 4090 $0.159; H100 SXM $0.162; H100 PCIe $0.181; A100 $0.243; L40S $0.290. The 5090 is 3.3x cheaper than the 4090.
- p95 under 8 s: RTX 5090 $0.048; H100 SXM $0.099; A100 $0.106; RTX 4090 $0.159; H100 PCIe $0.181; L40S $0.290; RTX 3090 $0.490.
- p95 under 12 s: RTX 5090 $0.048; RTX 4090 $0.065; H100 SXM $0.099; A100 $0.106; L40S $0.121.
- No latency limit: RTX 5090 $0.038; RTX 4090 $0.056; L40S $0.072; RTX 3090 and A100 $0.082; H100 SXM $0.099; H100 PCIe $0.122.

The H100 PCIe was never the cheapest card at any target here. Against the H100 SXM it was 0.53 to 0.65 times as fast (104 vs 163 tokens/s at 1 at once, 3,605 vs 6,102 at 64, 5,336 vs 9,994 at 256) for 0.66 times the price, so the SXM was cheaper per token at every level.

## Two things to know

- **The RTX 4090 ran out of KV cache at 256 at once.** It has 94,688 tokens of KV cache; 256 requests of about 768 tokens each need about 197,000. vLLM's own counter shows 170 preemptions during that level (0 before it), and the mean first token took 12.07 s against 0.65 s at 64. Its 256 row is real but is a queue, not 256 requests served together. No other level on any of the three cards had preemptions.
- **1 at once was uneven on the RTX 4090 and L40S** (p50 4.10 vs p95 5.23 s, and 4.61 vs 5.49 s), while the H100 PCIe was steady (2.38 vs 2.39 s). Why was not tested; the host CPU is one candidate.

## Limits

- One machine per card, one run per level, one day's vast.ai price. Two machines of the same card can differ; the two RTX 5090 hosts in this corpus served within about 4% of each other.
- Cost assumes the GPU is busy the whole window. Idle time in a real day raises it. Cost scales with price: re-price with `cheapest.py --price "4090=..."` or on the site.
- Synthetic prompts (unique prefix, `ignore_eos`).
- The WARNING lines at the end of each `server.log` are vLLM shutting down after the last level, when the script stopped it.

## Files

One `planb-files` archive per card (tar.gz; a phone download names it `.tgz.gz`, open with `tar xzf`): server log, /metrics before and after each level, meter events, reconcile output, the report, `corpus-rows.csv`, and the exact `planb.sh` and meter that ran.

- `planb-4090-files.tgz.gz`
- `planb-l40s-files.tgz.gz`
- `planb-h100pcie-files.tgz.gz`
