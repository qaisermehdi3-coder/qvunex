#!/usr/bin/env bash
# Qvunex: how much does a repeated prompt lift vLLM throughput? Prepared 8 Dec 2026,
# v3 11 Dec 2026 (cache-off arm, suggested by Abdullah Naseer on dev.to).
# v4 12 Dec 2026: KV cache use sampled once a second during every run (kv-TAG.txt),
# reported as peak and mean while requests ran (also asked for by Abdullah).
# v5 12 Dec 2026: adds median, p95 and the share of samples at or above 90%, so a brief
# spike can be told apart from sitting near full for most of the run.
# v6 12 Dec 2026: the per-second file also records vllm:num_preemptions_total, so a
# second where KV is near full can be checked for preemptions (asked by Abdullah Naseer).
# Spheron's public "dedicated-endpoints" rows (github.com/spheronai/gpu-benchmarks)
# send the same prompt with every request, so vLLM's prefix cache can help; their
# README says so but does not say by how much. This measures it on one GPU with
# THEIR client (benchmark.py, pinned commit), once with unique prompts (their
# client as shipped) and once with one prompt repeated, back to back per level.
#
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/prefixlift.sh | bash -s -- RATE
#
# RATE = dollars per hour for the rented GPU. Optional: MODEL (default
# unsloth/Meta-Llama-3.1-8B-Instruct, an ungated copy of Llama-3.1-8B-Instruct),
# then extra vLLM flags (default "--max-model-len 4096").
# Workload shape (optional, set on the bash side of the pipe):
#   ... | PL_WORDS=880 PL_MAXTOK=1000 bash -s -- RATE
# PL_WORDS = --input-words for the client (default 160, about 230 prompt tokens
# with the Llama-3.1 chat template), PL_MAXTOK = --max-tokens (default 256),
# PL_LEVELS = requests at once (default "1 4 8 16 32"; the last one is repeated).
# PL_CACHEOFF = 1 (default) adds a third arm: the server is restarted with
# --no-enable-prefix-caching and one fixed prompt is repeated again at every
# level (o-N), so "identical prompt" and "warm cache" can be told apart.
# PL_CACHEOFF=0 skips it.
# When it prints ALL DONE, download report-prefixlift.txt and prefixlift-files.tgz
# from /vllm-workspace, then DESTROY the instance.

set -u
ROOT=${QVUNEX_OUT:-/workspace/prefixlift}
mkdir -p "$ROOT" 2>/dev/null || ROOT="$HOME/qvunex-prefixlift"
mkdir -p "$ROOT" || { echo "cannot create $ROOT; set QVUNEX_OUT"; exit 1; }
export QVUNEX_OUT="$ROOT"
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main

if [ "${PL_INNER:-}" != "1" ]; then
  curl -sL "$RAW/prefixlift.sh" -o "$ROOT/prefixlift.sh"
  PL_INNER=1 nohup bash "$ROOT/prefixlift.sh" "$@" > "$ROOT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $ROOT/report.txt)"
  sleep 3
  exec tail -n +1 -F "$ROOT/report.txt" 2>/dev/null
fi

RATE=${1:?usage: prefixlift.sh RATE [MODEL] [EXTRA_VLLM_FLAGS]}
MODEL=${2:-unsloth/Meta-Llama-3.1-8B-Instruct}
EXTRA=${3:---max-model-len 4096}
LEVELS=${PL_LEVELS:-1 4 8 16 32}
LAST=${LEVELS##* }
WORDS=${PL_WORDS:-160}
MAXTOK=${PL_MAXTOK:-256}
CACHEOFF=${PL_CACHEOFF:-1}
PORT=8000
SPH=323d10ae9b291b48a40df8a0ef9730b5418d16a1
REP=$ROOT/report.txt
: > "$REP"
say() { echo "$*" | tee -a "$REP"; }
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0 OPENAI_API_KEY=local-test

say "QVUNEX - REPEATED PROMPT vs UNIQUE PROMPTS, SAME GPU, SAME SERVER"
say "date_utc   $(date -u +%FT%TZ)"
say "gpu        $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
say "cpu        $(lscpu | sed -n 's/^Model name: *//p' | head -1), nproc $(nproc)"
say "vllm       $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
say "model      $MODEL"
say "flags      $EXTRA (everything else default)"
say "price      \$$RATE per hour"
curl -sL "https://raw.githubusercontent.com/spheronai/gpu-benchmarks/$SPH/benchmark.py" -o "$ROOT/benchmark.py"
say "client     spheronai/gpu-benchmarks benchmark.py @ ${SPH:0:7}, md5 $(md5sum "$ROOT/benchmark.py" | cut -c1-8)"
say "script     prefixlift.sh md5 $(md5sum "$ROOT/prefixlift.sh" | cut -c1-8)"
say "load       --input-words $WORDS, --max-tokens $MAXTOK, temperature 0, levels $LEVELS,"
say "           requests per level max(16, 2 x level), 4 warm-up requests excluded"
say "kv sample  vllm:kv_cache_usage_perc and running/waiting read from /metrics once a second during each run"
say "cache-off  $([ "$CACHEOFF" = 1 ] && echo "yes: one prompt repeated with --no-enable-prefix-caching (o-N)" || echo "skipped (PL_CACHEOFF=0)")"
say ""

# "same" mode: the shipped client with prompt() replaced by one fixed prompt
cat > "$ROOT/same.py" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import benchmark
fixed = benchmark.prompt(int(sys.argv[2]))
benchmark.prompt = lambda words: fixed
sys.argv = ["benchmark.py"] + sys.argv[3:]
raise SystemExit(benchmark.main())
PY

t=$(date +%s)
python3 - "$MODEL" <<'PY' >> "$ROOT/run.out" 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
PY
say "download   $(( $(date +%s) - t )) s"
[ -d /vllm-workspace ] && pkill -f "bin/vllm serve" 2>/dev/null && sleep 5
start_server() { # log-file extra-flags ; returns 1 if the server died
  local log=$1 flags=$2 t=$(date +%s)
  nohup vllm serve "$MODEL" --port $PORT $flags > "$log" 2>&1 &
  SPID=$!
  until curl -sf --noproxy "*" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 $SPID 2>/dev/null; then
      say "SERVER FAILED TO START. Last log lines:"
      grep -v -E '^\s*$' "$log" | tail -n 15 | cut -c1-300 | tee -a "$REP"
      return 1
    fi
    sleep 1
  done
  say "start-up   $(( $(date +%s) - t )) s"
  say "prefix     $(grep -o -E 'enable_prefix_caching=[A-Za-z]+' "$log" | head -1)"
  grep -h -E 'GPU KV cache size' "$log" | tail -n 1 | sed 's/^.*\] /kv         /' | tee -a "$REP"
  say ""
}
stop_server() { # wait for the server to exit and the GPU memory to be freed
  kill $SPID 2>/dev/null
  for i in $(seq 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  pkill -f "bin/vllm serve" 2>/dev/null
  for i in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1)
    [ "${used:-0}" -lt 1500 ] 2>/dev/null && break; sleep 1
  done
  sleep 3
}
start_server "$ROOT/server.log" "$EXTRA" || exit 1

URL=http://127.0.0.1:$PORT/v1/chat/completions
metrics() { curl -s --noproxy "*" "http://127.0.0.1:$PORT/metrics" > "$1"; }
phase() { # mode level tag
  local m=$1 c=$2 tag=$3 n=$(( 2 * $2 )); [ $n -lt 16 ] && n=16
  metrics "$ROOT/m-$tag-before.txt"
  ( while :; do
      ts=$(date +%s.%N)
      curl -s --noproxy "*" "http://127.0.0.1:$PORT/metrics" \
        | grep -E '^vllm:(kv_cache_usage_perc|num_requests_running|num_requests_waiting|num_preemptions_total)[{ ]' \
        | sed "s/^/$ts /"
      sleep 1
    done ) > "$ROOT/kv-$tag.txt" 2>/dev/null &
  local kvpid=$!
  if [ "$m" = unique ]; then
    python3 "$ROOT/benchmark.py" --url $URL --model "$MODEL" --concurrency $c --requests $n --input-words $WORDS --max-tokens $MAXTOK --output "$ROOT/$tag.json" >> "$ROOT/run.out" 2>&1
  else
    python3 "$ROOT/same.py" "$ROOT" $WORDS --url $URL --model "$MODEL" --concurrency $c --requests $n --input-words $WORDS --max-tokens $MAXTOK --output "$ROOT/$tag.json" >> "$ROOT/run.out" 2>&1
  fi
  kill $kvpid 2>/dev/null; wait $kvpid 2>/dev/null
  metrics "$ROOT/m-$tag-after.txt"
  python3 "$ROOT/line.py" "$ROOT" "$tag" "${CACHE_STATE:-on}" | tee -a "$REP"
}
cat > "$ROOT/line.py" <<'PY'
import json, os, re, sys
d, tag = sys.argv[1], sys.argv[2]
def ctr(p, name):
    try:
        for l in open(p):
            if l.startswith(name + "{"):
                return float(l.rsplit(" ", 1)[1])
    except OSError:
        pass
    return None
dl = lambda n: (lambda a, b: None if a is None or b is None else b - a)(
    ctr(f"{d}/m-{tag}-before.txt", n), ctr(f"{d}/m-{tag}-after.txt", n))
q, h = dl("vllm:prefix_cache_queries_total"), dl("vllm:prefix_cache_hits_total")
pre = dl("vllm:num_preemptions_total")
# KV cache use sampled during the run: per sample, mean over engines; keep samples
# where at least one request was running. Unknown (no samples) is never shown as 0.
samples = {}
try:
    for l in open(f"{d}/kv-{tag}.txt"):
        parts = l.split()
        if len(parts) < 3:
            continue
        ts, name, val = parts[0], parts[1].split("{")[0], parts[-1]
        try:
            v = float(val)
        except ValueError:
            continue
        samples.setdefault(ts, {}).setdefault(name, []).append(v)
except OSError:
    pass
kv = [sum(s["vllm:kv_cache_usage_perc"]) / len(s["vllm:kv_cache_usage_perc"])
      for s in samples.values()
      if s.get("vllm:kv_cache_usage_perc") and sum(s.get("vllm:num_requests_running", [0])) > 0]
def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]
kvtxt = "unknown" if not kv else (
    f"peak {100 * max(kv):.0f}% / p95 {100 * pct(kv, 0.95):.0f}% / median {100 * pct(kv, 0.5):.0f}% / "
    f"mean {100 * sum(kv) / len(kv):.0f}%, {100 * sum(1 for x in kv if x >= 0.9) / len(kv):.0f}% of samples at 90%+ "
    f"({len(kv)} samples, ~1 s apart)")
if len(sys.argv) > 3 and sys.argv[3] == "off":
    hit = "n/a (cache off)" if not q else f"{100 * h / q:.0f}% (cache off)"
else:
    hit = "unknown" if not q else f"{100 * h / q:.0f}%"
try:
    L = json.load(open(f"{d}/{tag}.json"))["levels"][0]
except Exception as e:
    print(f"  {tag:<12} no result ({type(e).__name__}); see run.out"); sys.exit()
ok = L["successful_requests"]
f = lambda x, u="": "unknown" if x is None else f"{x:,.1f}{u}"
out_each = L["completion_tokens"] / ok if ok and L["completion_tokens"] is not None else None
in_each = L["prompt_tokens"] / ok if ok and L["prompt_tokens"] is not None else None
print(f"  {tag:<12} {f(L['output_tok_s'])} out tok/s, TTFT p50 {f(L['ttft_p50_ms'], ' ms')} / p95 {f(L['ttft_p95_ms'], ' ms')}, "
      f"TPOT p50 {f(L['tpot_estimate_p50_ms'], ' ms')}, {ok}/{L['attempted_requests']} ok, "
      f"prompt {f(in_each)} / answer {f(out_each)} tokens each, prefix cache hits {hit}, "
      f"preemptions {'unknown' if pre is None else int(pre)}, KV use {kvtxt}")
PY

say "Per level: unique prompts first, then the same prompt repeated (u-N, s-N)."
for c in $LEVELS; do phase unique $c u-$c; phase same $c s-$c; done
say ""
say "Repeat at $LAST, other order, to see run-to-run noise:"
phase same $LAST s-${LAST}b; phase unique $LAST u-${LAST}b
say ""
if [ "$CACHEOFF" = 1 ]; then
  say "Cache-off arm: server restarted with --no-enable-prefix-caching, one fixed prompt"
  say "repeated as in the s-N runs, every level (o-N). Compare o-N with s-N for the cache effect and"
  say "with u-N for the effect of an identical prompt alone."
  stop_server
  if start_server "$ROOT/server-cacheoff.log" "$EXTRA --no-enable-prefix-caching"; then
    CACHE_STATE=off
    for c in $LEVELS; do phase same $c o-$c; done
    CACHE_STATE=on
    say ""
  else
    say "Cache-off arm skipped: the server did not start with --no-enable-prefix-caching."
    say ""
  fi
fi
if [ "$WORDS" = 160 ] && [ "$MAXTOK" = 256 ]; then
  say "For reference, spheronai/gpu-benchmarks rows 238-242 (Llama-3.1-8B-Instruct,"
  say "RTX 4090, vLLM managed default, same prompt, 220 in / 256 out, 21 Nov 2026):"
  say "  1: 53.1, 4: 205.3, 8: 406.8, 16: 792.0, 32: 1,421.7 output tok/s"
  say ""
fi
say "WHAT THIS DOES NOT TELL YOU"
say "  One GPU, one model, one run per level (plus one repeat at $LAST). Prompt length"
say "  is set in words; the real token count per prompt is printed above."
[ "$CACHEOFF" = 1 ] && say "  The cache-off arm runs on a restarted server, after the other runs."
say ""
stop_server
if [ -d /vllm-workspace ]; then
  cp "$REP" /vllm-workspace/report-prefixlift.txt
  tar czf /tmp/prefixlift-files.tgz --warning=no-file-changed -C "$ROOT" . && mv /tmp/prefixlift-files.tgz /vllm-workspace/
  say "Files: /vllm-workspace/report-prefixlift.txt and /vllm-workspace/prefixlift-files.tgz"
fi
say "ALL DONE. Download report-prefixlift.txt and prefixlift-files.tgz. On a rented GPU, DESTROY the instance."
