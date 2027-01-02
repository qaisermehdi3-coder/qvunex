# qvunex_router: send each request to the cheapest backend that is fast enough

[`qvunex_router.py`](qvunex_router.py) sits between your app and several
OpenAI-compatible backends (your own vLLM servers or API providers). For each
request it picks the cheapest backend whose recent p95 answer time meets your
target, and moves on if a backend fails or times out. One file, Python standard
library only. Version 0.3, early.

Rung 3 of the [Qvunex ladder](README.md): meter, standard, **router**. It uses the
same rule as the meter: an unknown cost is never treated as zero.

## Try it

**Fastest way: [open the 2-minute demo in Google Colab](https://colab.research.google.com/github/qaisermehdi3-coder/qvunex/blob/main/notebooks/router_demo.ipynb)**. It needs only a free Gemini key and no GPU.

**Want it on your real traffic?** I'll set it up with you for free. After a month you pay 20% of what it saved you, nothing if it saved nothing. For teams spending $1,000+ a month on LLM APIs or GPU servers. Email qvunexaudit@gmail.com.

```bash
python3 qvunex_router.py --selftest                      # routing logic, on your machine
python3 qvunex_router.py --example-config > backends.json # edit it
python3 qvunex_router.py --config backends.json --target-p95 8 --port 8088
# point your app at http://localhost:8088/v1   (POST /v1/chat/completions)
# GET http://localhost:8088/qvunex/stats shows what it chose and why
```

From Python or a notebook:

```python
from qvunex_router import Router, load_config
r = Router(load_config("backends.json"), target_p95=8)
reply, info = r.chat({"messages": [{"role": "user", "content": "hi"}]})
print(info)   # backend, why, seconds, seconds_total, cost
```

For your own GPU, put its measured cost per 1M output tokens in `price_out`
(find it for your card and answer time at
[qaisermehdi3-coder.github.io/qvunex](https://qaisermehdi3-coder.github.io/qvunex/)).

## Rules it keeps

- A backend with no price, or a reply with no token counts, is "cost unknown" and
  ranked after every backend whose cost is known. Never $0.
- Speed is judged from what the router has seen. A backend is "exploring" until it
  has `--min-samples` answers. Once one backend meets the target, unproven ones get
  only one request in every `--explore-every` (default 5), and that trial request
  gives up after `--explore-timeout` seconds (default: the target) and moves on.
- If nothing meets the target, it uses the fastest one and says so.
- `seconds` is the answering backend's time; `seconds_total` is what the caller
  waited, including backends that failed or timed out first.
- Streaming (`stream=true`) is passed through as it arrives. The router asks for
  token counts in the last chunk; if none come, the cost is unknown. It moves to
  another backend only before the first chunk; a failure mid-answer reaches the
  caller as an error, never a silent switch.

## Tested live, 31 Dec 2026

Google Colab, Gemini's OpenAI-compatible endpoint, three backends: gemini-3.8-flash,
gemini-3.5-flash-lite, and a model name that does not exist. **The prices were made
up for the test** (to check the ranking), so no cost figure here is real.

- Real failures handled by moving to the next backend: HTTP 503 (overloaded),
  HTTP 404 (no such model), and read timeouts. Token counts read on every answer.
- The first run found two problems, both fixed in 0.1: the reported time hid a
  ~60 s wait on a backend that timed out, and unproven backends got too many real
  requests.
- Second run, target p95 30 s, 12 requests: all 12 answered by flash-lite (p95
  4.26 s, cost known on all 12). gemini-3.8-flash timed out twice at the 30 s limit;
  those two requests show `seconds_total` 30.8 s and 30.6 s against answers of
  0.8 s and 0.6 s. The broken backend was tried once (404) and not again.
- Streaming (version 0.2), same evening, 5 streamed requests to flash-lite: the
  404 backend was skipped before the first chunk; first chunk after 0.41 to 3.74 s,
  whole answer 0.86 to 4.12 s, 7 to 8 chunks passed through each time, and token
  counts arrived in the last chunk on all 5, so every cost was known.
- Own GPU plus an API, same night: vLLM 0.27.1 serving Qwen2.5-0.5B-Instruct on a
  free Colab T4, next to gemini-3.5-flash-lite, target p95 3 s. After trying both,
  7 of the first 9 requests went to the vLLM server (cheaper in the test, p95
  1.87 s); Gemini got 2, enough to measure it (p95 4.44 s, over the target).
  Streaming from vLLM worked too (86 to 103 chunks, token counts in the last chunk).
  Then the vLLM server was switched off: the next request got "connection refused"
  from it and was answered by Gemini, 0.86 s in total, and the rest went to Gemini.

  - Trial time limit (version 0.3), 1 Jan 2027: with flash-lite proven and a 3 s target, four trial requests to the slow gemini-3.8-flash each gave up at 3.0 s and were answered by flash-lite in about 0.7 s, 3.7 s in total (before 0.3 a slow trial could cost up to the 30 s timeout).

## Savings report (version 0.4)

`python3 qvunex_router.py --config backends.json --savings OLD_BACKEND --since 2027-01-01 --until 2027-02-01` reads the router's log and prices the same tokens at your old backend's price: what you paid, what you would have paid, the difference, and 20% of it. Requests of unknown cost are listed apart, never counted as zero. If the router cost more, it says so and the fee is $0. Fair only when every backend serves the same model.

Live on Gemini, 1 Jan 2027: 7 answers (one streamed) logged with known cost, 1 failed attempt counted, 0 log lines lost. With a cheaper baseline it reported "cost $0.0006 more, fee $0". The first live run also showed "$-0.0000" on an equal cost; fixed the same hour.

2 Jan 2027, from the Colab demo: 8 requests, one answered by the cheaper backend; the report showed the saving (0.6% of baseline) but printed it as "$0.0000". Fixed the same hour: amounts under one cent now show six decimals.

## Not done yet

- Embeddings.
- Not yet run on anyone's real traffic, or with more than two live backends.
- One provider, one small self-hosted model, one evening.
- Whether Gemini counts thinking tokens in `completion_tokens` is not checked
  (gemini-3.8-flash never answered in the test).

Want to try it on your own traffic? qvunexaudit@gmail.com

## How it differs from LiteLLM's router

LiteLLM's Router can pick the cheapest deployment or the fastest one, as separate strategies. It does not pick the cheapest one that still meets a latency target, which is what this router does. On litellm 1.116.0 (checked 31 Dec 2026) its cost-based routing also has two open bugs: sync calls are refused ([#45718](https://github.com/BerriAI/litellm/issues/45718)), and provider-prefixed names like openai/gpt-4o-mini lose their price ([#35787](https://github.com/BerriAI/litellm/issues/35787)). LiteLLM does far more (many providers, a proxy, budgets, keys). This router does one thing.

LiteLLM's newer adaptive router picks a model by request type, quality and price. Its docs say: "Latency isn't scored; a slow model can still win on quality + cost" ([adaptive router docs](https://docs.litellm.ai/docs/adaptive_router), checked 1 Jan 2027).

LiteLLM's latency-based routing counts a deployment with no latency samples as 0 latency, so an untested backend wins the next request on each worker ([PR #39970](https://github.com/BerriAI/litellm/pull/39970), merged). This router gives an untested backend only one request in every --explore-every, with a time limit.
