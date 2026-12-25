#!/usr/bin/env bash
# cr.sh - Qvunex check of CloudRift's published RTX 4090 number (Qwen3-Coder-30B-A3B AWQ, 2,259 tok/s, $0.044/1M).
# Qvunex, Qaiser Mehdi, 25 Dec 2026.
#
# Question: their figure is measured at 400 requests at once, where their own raw output shows a mean
# time to first token of about 158 s. What do tokens/s and cost per 1M look like at loads where the
# first token comes back in seconds, and what does vLLM's own /metrics say (running, waiting, KV, preemptions)?
#
# Run in the vast.ai Jupyter terminal of a vLLM instance:
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/cr.sh | bash -s -- RATE
# RATE = dollars per hour for the rented GPU.
# Their settings (blog, Oct 2025): vllm bench serve, random 1000 in / 1000 out, --ignore-eos, 1,200 prompts,
# concurrency 400, --max-model-len 8192, --kv-cache-dtype fp8. They used vllm-openai:latest (Oct 2025); this
# runs the image's vLLM and prints its version, so absolute numbers can differ from theirs.
# Levels: 16, 32, 64, 128 at once (3 x level prompts, at least 64), then 400 at once with 1,200 prompts (theirs).
# One discarded warm-up first. When it prints ALL DONE, download report-cr.txt and cr-files.tgz from
# /vllm-workspace, then DESTROY the instance.

set -u
ROOT=${QVUNEX_OUT:-/workspace/cr}
mkdir -p "$ROOT" 2>/dev/null || ROOT="$HOME/qvunex-cr"
mkdir -p "$ROOT" || { echo "cannot create $ROOT; set QVUNEX_OUT"; exit 1; }
export QVUNEX_OUT="$ROOT"
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main

if [ "${CR_INNER:-}" != "1" ]; then
  curl -sL "$RAW/cr.sh" -o "$ROOT/cr.sh"
  CR_INNER=1 nohup bash "$ROOT/cr.sh" "$@" > "$ROOT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $ROOT/report.txt)"
  echo "This terminal now only shows the report. To type anything else, open a new terminal."
  sleep 3
  exec tail -n +1 -F "$ROOT/report.txt" 2>/dev/null
fi

RATE=${1:?usage: cr.sh RATE}
for p in $(pgrep -f "cr.sh"); do [ "$p" != "$$" ] && [ "$p" != "$PPID" ] && kill "$p" 2>/dev/null; done
pkill -f "vllm bench" 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 5
MODEL=${CR_MODEL:-QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ}
LEVELS=${CR_LEVELS:-16 32 64 128 400}
THEIRS=0.36
PORT=8000
REP=$ROOT/report.txt
: > "$REP"
say() { echo "$*" | tee -a "$REP"; }
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0

VV=$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)
say "QVUNEX - CLOUDRIFT RTX 4090 NUMBER: COST AT A USABLE WAIT"
say "date_utc   $(date -u +%FT%TZ)"
say "gpu        $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
say "cpu        $(lscpu | sed -n 's/^Model name: *//p' | head -1), nproc $(nproc)"
say "vllm       ${VV:-unknown}"
say "model      $MODEL"
say "price      \$$RATE per hour (their page: \$$THEIRS)"
say "script     cr.sh md5 $(md5sum "$ROOT/cr.sh" | cut -c1-8)"
say "load       vllm bench serve, random 1000 in / 1000 out, --ignore-eos; levels $LEVELS"
say ""
if [ -z "$VV" ]; then say "vLLM does not import on this image; stopping. DESTROY the instance."; exit 1; fi

t=$(date +%s)
python3 - "$MODEL" <<'PY' >> "$ROOT/run.out" 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "*.py"])
PY
say "download   $(( $(date +%s) - t )) s"
t=$(date +%s)
nohup vllm serve "$MODEL" --port $PORT --max-model-len 8192 --kv-cache-dtype fp8 > "$ROOT/server.log" 2>&1 &
SPID=$!
until curl -sf --noproxy "*" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 $SPID 2>/dev/null; then
    say "SERVER FAILED TO START. Last log lines:"
    grep -v -E '^\s*$' "$ROOT/server.log" | tail -n 15 | cut -c1-300 | tee -a "$REP"
    exit 1
  fi
  sleep 2
done
say "server     vllm serve $MODEL --max-model-len 8192 --kv-cache-dtype fp8 (their flags; everything else default)"
say "start-up   $(( $(date +%s) - t )) s"
grep -h -E 'KV cache size|Maximum concurrency' "$ROOT/server.log" | tail -n 2 | sed 's/^.*\] /kv         /' | tee -a "$REP"
grep -h -o -E 'max_num_seqs=[0-9]+' "$ROOT/server.log" | head -1 | sed 's/^/limit      /' | tee -a "$REP"
say ""

sampler() { # file ; one line a second: unix-time running waiting kv-use preemptions-total
  while :; do
    m=$(curl -s --noproxy "*" "http://127.0.0.1:$PORT/metrics")
    r=$(echo "$m" | grep -E '^vllm:num_requests_running' | head -1 | awk '{print $NF}')
    w=$(echo "$m" | grep -E '^vllm:num_requests_waiting' | head -1 | awk '{print $NF}')
    k=$(echo "$m" | grep -E '^vllm:(gpu|kv)_cache_usage_perc' | head -1 | awk '{print $NF}')
    p=$(echo "$m" | grep -E '^vllm:num_preemptions_total' | head -1 | awk '{print $NF}')
    echo "$(date +%s.%N | cut -c1-14) ${r:-NA} ${w:-NA} ${k:-NA} ${p:-NA}" >> "$1"
    sleep 1
  done
}
bench() { # prompts concurrency tag
  vllm bench serve --backend vllm --model "$MODEL" --port $PORT --dataset-name random \
    --random-input-len 1000 --random-output-len 1000 --ignore-eos --num-prompts $1 --max-concurrency $2 \
    --seed 0 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,95,99 \
    --save-result --result-dir "$ROOT" --result-filename "$3.json" > "$ROOT/$3.log" 2>&1
}
say "Warm-up: 16 prompts at 16 at once, not counted."
bench 16 16 warmup
for c in $LEVELS; do
  if [ "$c" = 400 ]; then n=1200; else n=$(( c * 3 )); [ $n -lt 64 ] && n=64; fi
  tag=c$c
  sampler "$ROOT/m-$tag.txt" & SMP=$!
  t=$(date +%s)
  bench $n $c $tag
  sleep 2; kill $SMP 2>/dev/null; wait $SMP 2>/dev/null
  if [ -s "$ROOT/$tag.json" ]; then say "ran $tag ($n prompts): ok, $(( $(date +%s) - t )) s"; else
    say "ran $tag: FAILED. Last lines:"; grep -v -E '^\s*$' "$ROOT/$tag.log" | tail -n 4 | cut -c1-200 | tee -a "$REP"; fi
done
say ""

cat > "$ROOT/summary.py" <<'PY'
import json, os, sys
root, rate, theirs, levels = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split()
def num(x):
    try: return float(x)
    except Exception: return None
def g(d, *keys):
    for k in keys:
        if d.get(k) is not None: return d[k]
    return None
print("RESULTS (cost per 1M = price / output tokens per second, as on their page)")
for c in levels:
    tag = f"c{c}"
    try:
        d = json.load(open(f"{root}/{tag}.json"))
    except Exception:
        print(f"  {c:>4} at once: no result"); continue
    out = g(d, "output_throughput")
    smp = []
    if os.path.exists(f"{root}/m-{tag}.txt"):
        for line in open(f"{root}/m-{tag}.txt"):
            p = line.split()
            if len(p) == 5: smp.append([num(x) for x in p])
    run = [s[1] for s in smp if s[1] is not None]
    wait = [s[2] for s in smp if s[2] is not None]
    kv = [s[3] for s in smp if s[3] is not None]
    pre = [s[4] for s in smp if s[4] is not None]
    f = lambda x, n=0: "unknown" if x is None else f"{x:,.{n}f}"
    print(f"  {c:>4} at once: {f(out)} output tok/s, {d.get('completed')}/{d.get('num_prompts', '?')} ok, {f(g(d, 'duration'), 1)} s")
    print(f"        first token p50 {f(g(d, 'median_ttft_ms', 'p50_ttft_ms'))} ms, p99 {f(g(d, 'p99_ttft_ms'))} ms; "
          f"per token p50 {f(g(d, 'median_tpot_ms', 'p50_tpot_ms'), 1)} ms; whole answer p95 {f((g(d, 'p95_e2el_ms') or 0) / 1000, 1)} s")
    print(f"        /metrics: running max {f(max(run) if run else None)}, waiting max {f(max(wait) if wait else None)}, "
          f"KV peak {f(max(kv) * 100 if kv else None)}%, preemptions {f(pre[-1] - pre[0] if len(pre) > 1 else None)}")
    if out:
        print(f"        cost per 1M output tokens: ${rate / 3600 / out * 1e6:.3f} at ${rate}/h, ${theirs / 3600 / out * 1e6:.3f} at their ${theirs}/h")
PY
python3 "$ROOT/summary.py" "$ROOT" "$RATE" "$THEIRS" "$LEVELS" 2>> "$ROOT/run.out" | tee -a "$REP"
say ""
say "WHAT THIS DOES NOT TELL YOU"
say "  One GPU, one run per level, random prompts. vLLM version is the image's, not their Oct 2025 'latest'."
say "  At 400 at once most requests wait in vLLM's queue; 'waiting max' shows how many."
say ""
kill $SPID 2>/dev/null; sleep 3; pkill -f "vllm serve" 2>/dev/null
if [ -d /vllm-workspace ]; then
  cp "$REP" /vllm-workspace/report-cr.txt
  tar czf /tmp/cr-files.tgz --warning=no-file-changed -C "$ROOT" . && mv /tmp/cr-files.tgz /vllm-workspace/
  say "Files: /vllm-workspace/report-cr.txt and /vllm-workspace/cr-files.tgz"
fi
say "ALL DONE. Download report-cr.txt and cr-files.tgz. On a rented GPU, DESTROY the instance."
