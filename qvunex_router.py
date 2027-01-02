#!/usr/bin/env python3
"""qvunex_router.py - send each LLM request to the cheapest backend that is fast enough.

Version 0. One file, Python standard library only.

It sits between your app and several OpenAI-compatible backends (your own vLLM
servers, or API providers). For each request it picks the cheapest backend whose
recent p95 latency meets your target, and moves to the next one if a backend
errors or times out.

  python3 qvunex_router.py --example-config > backends.json   # edit it
  python3 qvunex_router.py --config backends.json --target-p95 8 --port 8088
  # then point your app at http://localhost:8088/v1 (POST /v1/chat/completions)
  # GET http://localhost:8088/qvunex/stats shows what it chose and why

  python3 qvunex_router.py --selftest     # checks the routing logic on this machine

  python3 qvunex_router.py --config backends.json --savings BASELINE [--since 2027-01-01 --until 2027-02-01]
  # reads the router's log and prints what the traffic cost against what the same
  # tokens would have cost on BASELINE (the backend you used before)

From Python (e.g. a notebook):
  from qvunex_router import Router, load_config
  r = Router(load_config("backends.json"), target_p95=8)
  reply, info = r.chat({"messages": [{"role": "user", "content": "hi"}]})

Rules it keeps:
- An unknown cost is never treated as zero. A backend with no price, or a reply
  with no usage numbers, is recorded as "cost unknown" and ranked after every
  backend whose cost is known.
- Speed is judged from what this router has seen, not from a spec sheet. Until a
  backend has --min-samples answers, it is still being tried out (exploring).
- If no backend meets the target, it uses the fastest one and says so.
- Once a backend meets the target, unproven backends get only one request in
  every --explore-every (default 5), so most real traffic is not used for trying.
- A trial request to an unproven backend, while a proven fast one exists, gives up
  after --explore-timeout seconds (default: the target) and moves on, so trying a
  slow backend never costs the caller the full --timeout.
- "seconds" is the answering backend's time; "seconds_total" is what the caller
  waited, including any backends that failed or timed out first.

Streaming (stream=true) is passed through as it arrives. The router asks the
backend to include token counts in the last chunk (stream_options.include_usage);
if none arrive, the cost is unknown. It can only move to another backend before
the first chunk reaches you; a backend that fails mid-answer is recorded as an
error and the caller sees the failure, never a silent switch.

Savings report (--savings): for every answered request in the log, the same input
and output token counts are priced at BASELINE's price and compared with what the
chosen backend cost. Requests whose cost is unknown (no price, no usage numbers)
are counted and listed apart, never added as zero, so the total covers only the
requests it can price. Failed attempts are counted; whether a provider billed them
is not known. The comparison is only fair when every backend serves the same
model: a different model writes a different number of tokens and may answer
better or worse, which this report cannot see.

Not done: embeddings, per-tenant limits, load-aware routing inside one backend.

backends.json: a list of objects
  name         any label
  base_url     e.g. http://localhost:8000/v1 or a provider's OpenAI-compatible URL
  model        model name sent to that backend
  api_key_env  name of the environment variable that holds the key (optional)
  price_in     USD per 1M input tokens (optional)
  price_out    USD per 1M output tokens (optional)
For your own GPU, put its measured cost per 1M output tokens in price_out and 0 in
price_in (the GPU costs the same per hour whatever the prompt); a measured value
for your GPU and answer time is at https://qaisermehdi3-coder.github.io/qvunex/
"""
import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_DEFAULT = os.path.expanduser("~/.qvunex/router.jsonl")


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    if not isinstance(cfg, list) or not cfg:
        raise SystemExit("config must be a non-empty JSON list of backends")
    for b in cfg:
        for k in ("name", "base_url", "model"):
            if not b.get(k):
                raise SystemExit(f"backend {b!r} is missing {k}")
    return cfg


class Backend:
    def __init__(self, d, window):
        self.name = d["name"]
        self.url = d["base_url"].rstrip("/") + "/chat/completions"
        self.model = d["model"]
        self.key_env = d.get("api_key_env")
        self.price_in = d.get("price_in")
        self.price_out = d.get("price_out")
        self.lat = deque(maxlen=window)   # seconds, successful answers only
        self.ok = 0
        self.errors = 0
        self.cooldown_until = 0.0
        self.cost_known = 0.0
        self.cost_unknown_calls = 0
        self.last_error = None

    def priced(self):
        return self.price_in is not None and self.price_out is not None

    def p95(self, min_samples):
        if len(self.lat) < min_samples:
            return None
        s = sorted(self.lat)
        return s[max(0, math.ceil(0.95 * len(s)) - 1)]

    def cost(self, usage):
        """USD for one reply, or None when it cannot be known."""
        if not self.priced() or not isinstance(usage, dict):
            return None
        pin, pout = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if not isinstance(pin, (int, float)) or not isinstance(pout, (int, float)):
            return None
        return (pin * self.price_in + pout * self.price_out) / 1e6


class Router:
    def __init__(self, cfg, target_p95=8.0, min_samples=5, window=50, timeout=60,
                 cooldown=30, log_path=LOG_DEFAULT, sender=None, explore_every=5, stream_sender=None,
                 explore_timeout=None):
        self.b = [Backend(d, window) for d in cfg]
        self.target = target_p95
        self.min_samples = min_samples
        self.timeout = timeout
        self.cooldown = cooldown
        self.log_path = log_path
        self.log_failures = 0
        self.lock = threading.Lock()
        self.tok_in, self.tok_out, self.tok_n = 0, 0, 0
        self.send = sender or self._http
        self.stream_send = stream_sender or self._http_stream
        self.explore_every = explore_every   # once something meets the target, try unproven backends only this often
        # a trial request to an unproven backend, while a proven fast one exists, gives up after this many seconds
        # (default: the target itself) and moves on, so trying never costs the caller up to the full timeout
        self.explore_timeout = explore_timeout
        self._local = threading.local()
        self.n_requests = 0

    # ---- choosing -------------------------------------------------------
    def _blended(self, b):
        """Expected USD per request from list prices and the traffic seen so far."""
        if not b.priced():
            return None
        if self.tok_n:
            tin, tout = self.tok_in / self.tok_n, self.tok_out / self.tok_n
        else:
            tin, tout = 500, 250
        return (tin * b.price_in + tout * b.price_out) / 1e6

    def order(self, now=None):
        """Backends in the order they will be tried, each with the reason."""
        now = time.time() if now is None else now
        with self.lock:
            live = [b for b in self.b if b.cooldown_until <= now]
            cooling = [b for b in self.b if b.cooldown_until > now]
            explore = [b for b in live if b.p95(self.min_samples) is None]
            proven_fast = [b for b in live if b.p95(self.min_samples) is not None
                           and b.p95(self.min_samples) <= self.target]
            if explore and proven_fast and self.n_requests % max(1, self.explore_every) != 0:
                explore = []   # real traffic goes to a proven backend; exploring waits its turn
            if explore:
                explore.sort(key=lambda b: len(b.lat))
                first = [(explore[0], "exploring: fewer than %d answers seen" % self.min_samples)]
                rest = [b for b in live if b is not explore[0]]
            else:
                first, rest = [], live
            fast = [b for b in rest if b.p95(self.min_samples) is not None and b.p95(self.min_samples) <= self.target]
            slow = [b for b in rest if b not in fast]
            known = sorted([b for b in fast if b.priced()], key=self._blended)
            unknown = [b for b in fast if not b.priced()]
            out = list(first)
            out += [(b, "fast enough, cost known") for b in known]
            out += [(b, "fast enough, cost unknown (ranked after known costs)") for b in unknown]
            slow.sort(key=lambda b: (b.p95(self.min_samples) is None, b.p95(self.min_samples) or 0))
            why_slow = ("nothing has met the target yet: fastest seen first" if not fast and not first
                        else "slower than the target or not measured yet: fallback")
            out += [(b, why_slow) for b in slow]
            out += [(b, "cooling down after an error: last resort") for b in cooling]
            return out

    # ---- sending --------------------------------------------------------
    def _request(self, b, body):
        data = json.dumps(body).encode()
        req = urllib.request.Request(b.url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        if b.key_env:
            key = os.environ.get(b.key_env)
            if not key:
                raise RuntimeError(f"environment variable {b.key_env} is not set")
            req.add_header("Authorization", "Bearer " + key)
        return req

    def attempt_timeout(self):
        """Timeout for the attempt in progress on this thread."""
        return getattr(self._local, "timeout", None) or self.timeout

    def _limit_for(self, why):
        if why.startswith("exploring") and any(
                b.p95(self.min_samples) is not None and b.p95(self.min_samples) <= self.target for b in self.b):
            return min(self.timeout, self.explore_timeout or self.target)
        return self.timeout

    def _http(self, b, body):
        with urllib.request.urlopen(self._request(b, body), timeout=self.attempt_timeout()) as r:
            return json.loads(r.read().decode())

    def _http_stream(self, b, body):
        r = urllib.request.urlopen(self._request(b, body), timeout=self.attempt_timeout())
        try:
            for line in r:
                yield line
        finally:
            r.close()

    def chat(self, body):
        if body.get("stream"):
            raise ValueError("stream=true: use chat_stream()")
        tried = []
        start = time.time()
        with self.lock:
            self.n_requests += 1
        for b, why in self.order():
            payload = dict(body, model=b.model)
            t0 = time.time()
            self._local.timeout = self._limit_for(why)
            try:
                reply = self.send(b, payload)
                dt = time.time() - t0
            except Exception as e:  # noqa: BLE001 - any failure moves to the next backend
                dt = time.time() - t0
                with self.lock:
                    b.errors += 1
                    b.last_error = f"{type(e).__name__}: {e}"[:200]
                    b.cooldown_until = time.time() + self.cooldown
                tried.append({"backend": b.name, "error": b.last_error, "seconds": round(dt, 3)})
                self._log({"t": t0, "backend": b.name, "why": why, "status": "error",
                           "seconds": round(dt, 3), "error": b.last_error})
                continue
            usage = reply.get("usage") if isinstance(reply, dict) else None
            cost = b.cost(usage)
            with self.lock:
                b.ok += 1
                b.lat.append(dt)
                if cost is None:
                    b.cost_unknown_calls += 1
                else:
                    b.cost_known += cost
                if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), (int, float)) \
                        and isinstance(usage.get("completion_tokens"), (int, float)):
                    self.tok_in += usage["prompt_tokens"]
                    self.tok_out += usage["completion_tokens"]
                    self.tok_n += 1
            info = {"backend": b.name, "why": why, "seconds": round(dt, 3),
                    "seconds_total": round(time.time() - start, 3),
                    "cost_usd": None if cost is None else round(cost, 8),
                    "cost": "unknown" if cost is None else "known", "failed_first": tried}
            self._log(dict(info, t=t0, status="ok", usage=usage))
            return reply, info
        raise RuntimeError("all backends failed: " + json.dumps(tried))

    @staticmethod
    def _usage_in(line):
        if not line.startswith(b"data:"):
            return None
        data = line[5:].strip()
        if not data or data == b"[DONE]":
            return None
        try:
            obj = json.loads(data)
        except ValueError:
            return None
        u = obj.get("usage") if isinstance(obj, dict) else None
        return u if isinstance(u, dict) else None

    def chat_stream(self, body):
        """Returns (lines, info). Iterate lines (raw SSE bytes) to pass them on;
        info gets seconds, cost and usage filled in when the stream ends."""
        body = dict(body, stream=True)
        so = dict(body.get("stream_options") or {})
        so.setdefault("include_usage", True)
        body["stream_options"] = so
        tried, start = [], time.time()
        with self.lock:
            self.n_requests += 1
        for b, why in self.order():
            payload = dict(body, model=b.model)
            t0 = time.time()
            self._local.timeout = self._limit_for(why)
            try:
                it = iter(self.stream_send(b, payload))
                first = next(it)
            except Exception as e:  # noqa: BLE001 - nothing sent to the caller yet, so try the next one
                if isinstance(e, StopIteration):
                    e = RuntimeError("empty stream")
                dt = time.time() - t0
                with self.lock:
                    b.errors += 1
                    b.last_error = f"{type(e).__name__}: {e}"[:200]
                    b.cooldown_until = time.time() + self.cooldown
                tried.append({"backend": b.name, "error": b.last_error, "seconds": round(dt, 3)})
                self._log({"t": t0, "backend": b.name, "why": why, "status": "error", "stream": True,
                           "seconds": round(dt, 3), "error": b.last_error})
                continue
            info = {"backend": b.name, "why": why, "stream": True,
                    "first_chunk_s": round(time.time() - t0, 3),
                    "first_chunk_total_s": round(time.time() - start, 3), "failed_first": tried}
            return self._relay(b, first, it, t0, start, info), info
        raise RuntimeError("all backends failed: " + json.dumps(tried))

    def _relay(self, b, first, it, t0, start, info):
        usage = None
        try:
            line = first
            while True:
                u = self._usage_in(line)
                if u:
                    usage = u
                yield line
                line = next(it)
        except StopIteration:
            pass
        except Exception as e:  # noqa: BLE001 - mid-stream failure: record it and let the caller see it
            with self.lock:
                b.errors += 1
                b.last_error = f"mid-stream {type(e).__name__}: {e}"[:200]
                b.cooldown_until = time.time() + self.cooldown
            info.update(status="error", error=b.last_error)
            self._log(dict(info, t=t0))
            raise
        dt = time.time() - t0
        cost = b.cost(usage)
        with self.lock:
            b.ok += 1
            b.lat.append(dt)
            if cost is None:
                b.cost_unknown_calls += 1
            else:
                b.cost_known += cost
            if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), (int, float)) \
                    and isinstance(usage.get("completion_tokens"), (int, float)):
                self.tok_in += usage["prompt_tokens"]
                self.tok_out += usage["completion_tokens"]
                self.tok_n += 1
        info.update(status="ok", seconds=round(dt, 3), seconds_total=round(time.time() - start, 3),
                    usage=usage, cost_usd=None if cost is None else round(cost, 8),
                    cost="unknown" if cost is None else "known")
        self._log(dict(info, t=t0))

    def _log(self, rec):
        if not self.log_path:
            return
        try:
            d = os.path.dirname(self.log_path)
            if d:
                os.makedirs(d, exist_ok=True)
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as e:
            # a lost line is a request the savings report cannot see: never lose it quietly
            with self.lock:
                self.log_failures += 1
                first = self.log_failures == 1
            if first:
                print(f"qvunex router: cannot write log {self.log_path}: {e} "
                      "(requests still served; /qvunex/stats counts lost lines)", file=sys.stderr)

    def stats(self):
        with self.lock:
            rows = []
            for b in self.b:
                p = b.p95(self.min_samples)
                rows.append({"backend": b.name, "answers": b.ok, "errors": b.errors,
                             "p95_s": None if p is None else round(p, 3),
                             "meets_target": None if p is None else p <= self.target,
                             "cost_known_usd": round(b.cost_known, 6),
                             "calls_cost_unknown": b.cost_unknown_calls,
                             "priced": b.priced(), "last_error": b.last_error})
        return {"target_p95_s": self.target, "min_samples": self.min_samples,
                "backends": rows, "log": self.log_path, "log_lines_lost": self.log_failures,
                "note": "costs are lower bounds while calls_cost_unknown > 0"}


def serve(router, port):
    class H(BaseHTTPRequestHandler):
        def _send(self, code, obj, extra=None):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/") == "/qvunex/stats":
                return self._send(200, router.stats())
            self._send(404, {"error": "use POST /v1/chat/completions or GET /qvunex/stats"})

        def do_POST(self):
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                return self._send(404, {"error": "only /v1/chat/completions in version 0"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if body.get("stream"):
                    lines, info = router.chat_stream(body)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("X-Qvunex-Backend", info["backend"])
                    self.end_headers()
                    self.close_connection = True
                    try:
                        for line in lines:
                            self.wfile.write(line)
                            self.wfile.flush()
                    except Exception:  # noqa: BLE001 - already recorded by the router; just end the response
                        pass
                    return
                reply, info = router.chat(body)
            except ValueError as e:
                return self._send(400, {"error": str(e)})
            except RuntimeError as e:
                return self._send(502, {"error": str(e)})
            self._send(200, reply, {"X-Qvunex-Backend": info["backend"],
                                    "X-Qvunex-Cost": info["cost"]})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"qvunex router on http://127.0.0.1:{port}/v1  (stats: /qvunex/stats)  target p95 {router.target:g} s")
    srv.serve_forever()


EXAMPLE = [
    {"name": "my-4090", "base_url": "http://localhost:8000/v1", "model": "Qwen/Qwen2.5-7B-Instruct",
     "price_in": 0, "price_out": 0.159},
    {"name": "provider-a", "base_url": "https://api.example.com/v1", "model": "some-model",
     "api_key_env": "PROVIDER_A_KEY", "price_in": 0.10, "price_out": 0.40},
    {"name": "provider-b-no-price", "base_url": "https://api.example.org/v1", "model": "other-model",
     "api_key_env": "PROVIDER_B_KEY"},
]


def _day(s):
    """'YYYY-MM-DD' (UTC) to unix time."""
    import calendar
    return calendar.timegm(time.strptime(s, "%Y-%m-%d"))


def savings(log_path, cfg, baseline, since=None, until=None):
    """Compare logged traffic with the same tokens on the baseline backend.

    Returns a dict; report_savings() prints it. Nothing unknown is counted as zero."""
    prices = {b["name"]: (b.get("price_in"), b.get("price_out")) for b in cfg}
    if baseline not in prices:
        raise SystemExit(f"--savings: no backend named {baseline!r} in the config")
    bin_, bout = prices[baseline]
    if bin_ is None or bout is None:
        raise SystemExit(f"--savings: baseline {baseline!r} has no price_in/price_out; "
                         "savings against an unknown price cannot be computed")
    out = {"baseline": baseline, "priced": 0, "actual": 0.0, "base": 0.0,
           "unknown": 0, "unknown_by": {}, "errors": 0, "bad_lines": 0,
           "by_backend": {}, "first": None, "last": None}
    try:
        f = open(log_path)
    except FileNotFoundError:
        raise SystemExit(f"--savings: no log at {log_path}")
    with f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                out["bad_lines"] += 1
                continue
            t = rec.get("t")
            if not isinstance(t, (int, float)):
                out["bad_lines"] += 1
                continue
            if (since is not None and t < since) or (until is not None and t >= until):
                continue
            out["first"] = t if out["first"] is None else min(out["first"], t)
            out["last"] = t if out["last"] is None else max(out["last"], t)
            if rec.get("status") != "ok":
                out["errors"] += 1
                continue
            name = rec.get("backend")
            u = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
            pin, pout = u.get("prompt_tokens"), u.get("completion_tokens")
            cin, cout = prices.get(name, (None, None))
            known = (isinstance(pin, (int, float)) and isinstance(pout, (int, float))
                     and cin is not None and cout is not None)
            bb = out["by_backend"].setdefault(name, {"requests": 0, "priced": 0})
            bb["requests"] += 1
            if not known:
                out["unknown"] += 1
                out["unknown_by"][name] = out["unknown_by"].get(name, 0) + 1
                continue
            out["priced"] += 1
            bb["priced"] += 1
            out["actual"] += (pin * cin + pout * cout) / 1e6
            out["base"] += (pin * bin_ + pout * bout) / 1e6
    return out


def _usd(x):
    """Dollars with enough decimals that a small amount never prints as $0.0000."""
    return f"${x:.4f}" if abs(x) >= 0.01 or x == 0 else f"${x:.6f}"


def report_savings(s):
    p = print
    when = ""
    if s["first"] is not None:
        f = lambda t: time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t))
        when = f" ({f(s['first'])} to {f(s['last'])})"
    p(f"SAVINGS against baseline {s['baseline']}{when}")
    p(f"  answered requests with known cost: {s['priced']}")
    for name, bb in sorted(s["by_backend"].items(), key=lambda kv: str(kv[0])):
        p(f"    {name}: {bb['requests']} answered, {bb['priced']} priced")
    p(f"  cost through the router:        {_usd(s['actual'])}")
    p(f"  same tokens on {s['baseline']}: {_usd(s['base'])}")
    saved = s["base"] - s["actual"]
    if s["priced"] == 0:
        p("  saved: unknown (no request could be priced)")
    elif saved > 0:
        p(f"  saved: {_usd(saved)} ({saved / s['base'] * 100:.1f}% of baseline)" if s["base"] > 0
          else f"  saved: {_usd(saved)}")
        p(f"  20% of saved: {_usd(saved * 0.2)}")
    elif saved == 0:
        p("  saved: $0 (same cost as baseline); 20% of saved: $0")
    else:
        p(f"  saved: none (router traffic cost {_usd(-saved)} more than baseline); 20% of saved: $0")
    if s["unknown"]:
        who = ", ".join(f"{k}: {v}" for k, v in sorted(s["unknown_by"].items(), key=lambda kv: str(kv[0])))
        p(f"  NOT INCLUDED: {s['unknown']} answered requests of unknown cost ({who}); "
          "the totals above leave them out")
    if s["errors"]:
        p(f"  failed attempts: {s['errors']} (not priced; whether a provider billed them is unknown)")
    if s["bad_lines"]:
        p(f"  unreadable log lines skipped: {s['bad_lines']}")
    p("  Fair only if every backend serves the same model (see the notes at the top of the file).")
    return saved


def selftest():
    """Routing logic against stand-in senders written here, not live providers."""
    fails = []

    def check(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)

    def fake(delays, usage=True, broken=()):
        def send(b, body):
            if b.name in broken:
                raise ConnectionError("down")
            time.sleep(0)  # no real waiting; latency is injected below
            r = {"choices": [{"message": {"content": "ok"}}], "model": body["model"]}
            if usage:
                r["usage"] = {"prompt_tokens": 100, "completion_tokens": 50}
            return r
        return send

    cfg = [{"name": "cheap-slow", "base_url": "x", "model": "m", "price_in": 0, "price_out": 0.05},
           {"name": "mid-fast", "base_url": "x", "model": "m", "price_in": 0.1, "price_out": 0.4},
           {"name": "pricey-fast", "base_url": "x", "model": "m", "price_in": 1, "price_out": 4},
           {"name": "free-unknown", "base_url": "x", "model": "m"}]
    r = Router(cfg, target_p95=8, min_samples=3, log_path=None, sender=fake({}))
    seen = [r.chat({"messages": []})[1]["backend"] for _ in range(12)]
    check("exploration tries every backend before choosing", set(seen) == {b["name"] for b in cfg})
    for b, lat in zip(r.b, (20.0, 2.0, 1.0, 1.5)):
        b.lat.clear()
        b.lat.extend([lat] * 5)
    names = [b.name for b, _ in r.order()]
    check("cheapest backend that meets the target goes first", names[0] == "mid-fast")
    check("unknown cost is ranked after known costs, not as free", names.index("free-unknown") > names.index("pricey-fast"))
    check("backend missing the target is fallback only", names[-1] == "cheap-slow")
    r.target = 30
    check("looser target lets the cheap slow backend win", r.order()[0][0].name == "cheap-slow")
    r.target = 8
    r.send = fake({}, broken=("mid-fast",))
    try:
        reply, info = r.chat({"messages": []})
        moved = info["backend"] == "pricey-fast" and info["failed_first"][0]["backend"] == "mid-fast"
    except Exception:  # noqa: BLE001
        moved = False
    check("an error moves to the next backend", moved)
    check("a failed backend cools down and drops to last", r.order()[-1][0].name == "mid-fast")
    r.send = fake({}, usage=False)
    reply, info = r.chat({"messages": []})
    check("reply without usage is cost unknown, never $0", info["cost"] == "unknown" and info["cost_usd"] is None)
    b0 = r.b[1]
    check("usage with missing token counts is cost unknown, never $0",
          b0.cost({}) is None and b0.cost({"prompt_tokens": 10}) is None and b0.cost({"prompt_tokens": 10, "completion_tokens": 5}) > 0)
    try:
        r.chat({"messages": [], "stream": True})
        check("chat() with stream=true points to chat_stream()", False)
    except ValueError:
        check("chat() with stream=true points to chat_stream()", True)

    CH = [b'data: {"choices":[{"delta":{"content":"hi"}}]}\n', b'\n',
          b'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":50}}\n', b'\n', b'data: [DONE]\n']
    seen_body = {}

    def sfake(b, body, usage=True, broken=(), mid=()):
        seen_body.update(body)
        if b.name in broken:
            raise ConnectionError("down")
        for i, c in enumerate(CH):
            if not usage and b'usage' in c:
                continue
            if b.name in mid and i == 2:
                raise ConnectionError("dropped")
            yield c
    rs = Router(cfg[:3], target_p95=8, min_samples=1, log_path=None, stream_sender=sfake)
    for b, lat in zip(rs.b, (20.0, 2.0, 1.0)):
        b.lat.append(lat)
    lines, info = rs.chat_stream({"messages": []})
    got = list(lines)
    check("stream lines pass through unchanged", got == CH)
    check("stream asks the backend for token counts", seen_body.get("stream_options", {}).get("include_usage") is True)
    check("stream usage from the last chunk makes the cost known", info["cost"] == "known" and info["cost_usd"] > 0)
    rs.stream_send = lambda b, body: sfake(b, body, usage=False)
    lines, info = rs.chat_stream({"messages": []})
    list(lines)
    check("stream with no usage chunk is cost unknown, never $0", info["cost"] == "unknown" and info["cost_usd"] is None)
    rs.stream_send = lambda b, body: sfake(b, body, broken=("mid-fast",))
    lines, info = rs.chat_stream({"messages": []})
    list(lines)
    check("stream fails over before the first chunk", info["backend"] == "pricey-fast" and info["failed_first"][0]["backend"] == "mid-fast")
    rs2 = Router(cfg[1:2], target_p95=8, min_samples=1, log_path=None,
                 stream_sender=lambda b, body: sfake(b, body, mid=("mid-fast",)))
    lines, info = rs2.chat_stream({"messages": []})
    try:
        list(lines)
        raised = False
    except ConnectionError:
        raised = True
    check("a mid-stream failure reaches the caller and is recorded", raised and rs2.b[0].errors == 1 and info.get("status") == "error")
    def slow_fail(b, body):
        if b.name == "mid-fast":
            time.sleep(0.2)
            raise TimeoutError("read timed out")
        return {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    r4 = Router(cfg[:3], target_p95=8, min_samples=1, cooldown=0, log_path=None, sender=slow_fail)
    for b, lat in zip(r4.b, (20.0, 2.0, 1.0)):
        b.lat.append(lat)
    _, info = r4.chat({"messages": []})
    check("seconds_total includes the time lost on a failed backend",
          info["backend"] == "pricey-fast" and info["seconds_total"] >= 0.2 > info["seconds"])
    r5 = Router(cfg[:2] + [{"name": "new-one", "base_url": "x", "model": "m", "price_in": 0, "price_out": 0.01}],
                target_p95=8, min_samples=1, log_path=None, sender=fake({}), explore_every=5)
    for b, lat in zip(r5.b, (20.0, 2.0)):
        b.lat.append(lat)
    picks = []
    for _ in range(5):
        picks.append(r5.chat({"messages": []})[1]["backend"])
        r5.b[2].lat.clear()   # keep it unproven
    check("with a proven fast backend, exploring takes 1 request in 5", picks.count("new-one") == 1)
    delays = {"slow-new": 5.0, "mid-fast": 0.0}
    holder = {}

    def timed(b, body):
        limit = holder["r"].attempt_timeout()
        holder.setdefault("limits", []).append((b.name, limit))
        if delays.get(b.name, 0) > limit:
            raise TimeoutError("read timed out")
        return {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    r6 = Router([cfg[1], {"name": "slow-new", "base_url": "x", "model": "m", "price_in": 0, "price_out": 0.001}],
                target_p95=2, min_samples=1, timeout=60, cooldown=0, log_path=None, sender=timed, explore_every=1)
    holder["r"] = r6
    r6.b[0].lat.append(1.0)
    _, info = r6.chat({"messages": []})
    lim = dict(holder["limits"])
    check("a trial of an unproven backend gives up at the target, not the full timeout, and moves on",
          lim.get("slow-new") == 2 and info["backend"] == "mid-fast" and lim.get("mid-fast") == 60)
    r2 = Router(cfg[:2], target_p95=0.5, min_samples=1, log_path=None, sender=fake({}))
    for b, lat in zip(r2.b, (3.0, 2.0)):
        b.lat.append(lat)
    o2 = r2.order()
    check("nothing meets the target: fastest is used, and it says so",
          o2[0][0].name == "mid-fast" and o2[0][1].startswith("nothing has met the target"))
    r3 = Router(cfg[:1], log_path=None, sender=fake({}, broken=("cheap-slow",)))
    try:
        r3.chat({"messages": []})
        check("all backends down raises an error", False)
    except RuntimeError:
        check("all backends down raises an error", True)

    # log writing: a bare file name works, and a failed write is counted, never silent
    import tempfile
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as td:
        os.chdir(td)
        try:
            rl = Router(cfg[:1], min_samples=1, log_path="bare.jsonl", sender=fake({}))
            rl.chat({"messages": []})
            check("log: a bare file name is written", os.path.exists("bare.jsonl"))
        finally:
            os.chdir(cwd)
        blocker = os.path.join(td, "blocker")
        open(blocker, "w").close()   # a file, so no folder can be made under it
        rb = Router(cfg[:1], min_samples=1, log_path=os.path.join(blocker, "y.jsonl"), sender=fake({}))
        import io, contextlib
        with contextlib.redirect_stderr(io.StringIO()):
            rb.chat({"messages": []})
        check("log: a failed write is counted in stats", rb.stats()["log_lines_lost"] == 1)

    # savings report
    import tempfile
    scfg = [{"name": "base", "base_url": "x", "model": "m", "price_in": 1, "price_out": 4},
            {"name": "cheap", "base_url": "x", "model": "m", "price_in": 0, "price_out": 0.5},
            {"name": "noprice", "base_url": "x", "model": "m"}]
    recs = [{"t": 100, "backend": "cheap", "status": "ok", "usage": {"prompt_tokens": 1000, "completion_tokens": 1000}},
            {"t": 101, "backend": "base", "status": "ok", "usage": {"prompt_tokens": 1000, "completion_tokens": 1000}},
            {"t": 102, "backend": "cheap", "status": "ok", "usage": None},
            {"t": 103, "backend": "noprice", "status": "ok", "usage": {"prompt_tokens": 10, "completion_tokens": 10}},
            {"t": 104, "backend": "cheap", "status": "error", "error": "x"},
            {"t": 999, "backend": "cheap", "status": "ok", "usage": {"prompt_tokens": 1000, "completion_tokens": 1000}}]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf:
        for rr in recs:
            tf.write(json.dumps(rr) + "\n")
        tf.write("not json\n")
    s = savings(tf.name, scfg, "base", since=0, until=500)
    check("savings: unknown cost counted apart, not as zero",
          s["unknown"] == 2 and s["priced"] == 2 and s["unknown_by"] == {"cheap": 1, "noprice": 1})
    check("savings: same tokens priced at baseline",
          abs(s["base"] - 0.010) < 1e-12 and abs(s["actual"] - 0.0055) < 1e-12)
    check("savings: window and bad lines", s["errors"] == 1 and s["bad_lines"] == 1 and s["last"] == 104)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        saved = report_savings(s)
    txt = buf.getvalue()
    check("savings: report shows the unknowns and the fee",
          abs(saved - 0.0045) < 1e-12 and "NOT INCLUDED: 2" in txt and "20% of saved: $0.0009" in txt)
    s2 = savings(tf.name, scfg, "cheap", since=0, until=500)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_savings(s2)
    check("savings: costing more than baseline means no fee", "saved: none" in buf.getvalue())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_savings(dict(s2, actual=0.001, base=0.001))
    check("savings: equal cost says so, with no minus sign", "same cost as baseline" in buf.getvalue()
          and "$-" not in buf.getvalue())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        report_savings(dict(s2, actual=0.00060, base=0.000604))
    check("savings: a small saving is not printed as $0.0000", "$0.000004" in buf.getvalue()
          and "saved: $0.0000 " not in buf.getvalue())
    try:
        savings(tf.name, scfg, "noprice")
        ok = False
    except SystemExit:
        ok = True
    check("savings: unpriced baseline refused", ok)
    os.unlink(tf.name)
    print(f"\n{len(fails)} failed" if fails else "\nall passed (routing logic only; stand-in backends, not live providers)")
    return 1 if fails else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config")
    ap.add_argument("--target-p95", type=float, default=8.0, help="seconds, whole answer, 95th percentile")
    ap.add_argument("--min-samples", type=int, default=5)
    ap.add_argument("--explore-every", type=int, default=5)
    ap.add_argument("--explore-timeout", type=float, default=None,
                    help="seconds a trial request may take before moving on (default: --target-p95)")
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--log", default=LOG_DEFAULT)
    ap.add_argument("--example-config", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--savings", metavar="BASELINE",
                    help="read the log and compare its cost with the same tokens on this backend")
    ap.add_argument("--since", help="with --savings: first day, YYYY-MM-DD (UTC)")
    ap.add_argument("--until", help="with --savings: day after the last, YYYY-MM-DD (UTC)")
    a = ap.parse_args(argv)
    if a.example_config:
        print(json.dumps(EXAMPLE, indent=2))
        return 0
    if a.selftest:
        return selftest()
    if not a.config:
        ap.error("--config is required (or --example-config / --selftest)")
    if a.savings:
        report_savings(savings(a.log, load_config(a.config), a.savings,
                               _day(a.since) if a.since else None, _day(a.until) if a.until else None))
        return 0
    r = Router(load_config(a.config), a.target_p95, a.min_samples, timeout=a.timeout, log_path=a.log,
               explore_every=a.explore_every, explore_timeout=a.explore_timeout)
    serve(r, a.port)


if __name__ == "__main__":
    sys.exit(main())
