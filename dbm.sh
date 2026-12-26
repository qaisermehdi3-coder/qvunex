#!/usr/bin/env bash
# dbm.sh - Qvunex check of Database Mart's RTX 4090 vLLM report (DeepSeek-R1-Distill-Qwen-7B, 100 in / 600 out, 300 requests).
# Qvunex, Qaiser Mehdi, 26 Dec 2026.
#
# Their page (databasemart.com/blog/vllm-gpu-benchmark-rtx4090, updated 29 Oct 2026) says online throughput is lower
# than offline "due to auto-optimization" that "reduces output tokens if GPU utilization is too high". From their own
# tables, offline runs made 600 output tokens per request and online runs 432-559 (22 for gemma-2-9b). Question: is that
# just answers ending at the model's stop token (no --ignore-eos), rather than anything vLLM does under load?
#
# Run in the vast.ai Jupyter terminal of a vLLM instance:
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/dbm.sh | bash -s -- RATE
# Runs, same server, same 300 random prompts (100 in / 600 out), all sent at once:
#   online-eos:   vllm bench serve without --ignore-eos (answers may stop early)
#   online-fixed: vllm bench serve with --ignore-eos (every answer 600 tokens)
#   offline:      vllm bench throughput, 300 prompts, 100 in / 600 out (a separate engine, server stopped first)
# When it prints ALL DONE, download report-dbm.txt and dbm-files.tgz from /vllm-workspace, then DESTROY the instance.

set -u
ROOT=${QVUNEX_OUT:-/workspace/dbm}
mkdir -p "$ROOT" 2>/dev/null || ROOT="$HOME/qvunex-dbm"
mkdir -p "$ROOT" || { echo "cannot create $ROOT; set QVUNEX_OUT"; exit 1; }
export QVUNEX_OUT="$ROOT"
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main

if [ "${DBM_INNER:-}" != "1" ]; then
  curl -sL "$RAW/dbm.sh" -o "$ROOT/dbm.sh"
  DBM_INNER=1 nohup bash "$ROOT/dbm.sh" "$@" > "$ROOT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $ROOT/report.txt)"
  echo "This terminal now only shows the report. To type anything else, open a new terminal."
  sleep 3
  exec tail -n +1 -F "$ROOT/report.txt" 2>/dev/null
fi

RATE=${1:?usage: dbm.sh RATE}
for p in $(pgrep -f "dbm.sh"); do [ "$p" != "$$" ] && [ "$p" != "$PPID" ] && kill "$p" 2>/dev/null; done
pkill -f "vllm bench" 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 5
MODEL=${DBM_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}
N=300
PORT=8000
REP=$ROOT/report.txt
: > "$REP"
say() { echo "$*" | tee -a "$REP"; }
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0

VV=$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)
say "QVUNEX - DATABASE MART RTX 4090 REPORT: WHY ONLINE LOOKS SLOWER"
say "date_utc   $(date -u +%FT%TZ)"
say "gpu        $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
say "cpu        $(lscpu | sed -n 's/^Model name: *//p' | head -1), nproc $(nproc)"
say "vllm       ${VV:-unknown}"
say "model      $MODEL (16-bit, as on their page), --max-model-len 4096"
say "price      \$$RATE per hour"
say "script     dbm.sh md5 $(md5sum "$ROOT/dbm.sh" | cut -c1-8)"
say "load       $N random prompts, 100 in / 600 out, all at once"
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
nohup vllm serve "$MODEL" --port $PORT --max-model-len 4096 > "$ROOT/server.log" 2>&1 &
SPID=$!
until curl -sf --noproxy "*" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 $SPID 2>/dev/null; then
    say "SERVER FAILED TO START. Last log lines:"
    grep -v -E '^\s*$' "$ROOT/server.log" | tail -n 15 | cut -c1-300 | tee -a "$REP"
    exit 1
  fi
  sleep 2
done
say "start-up   $(( $(date +%s) - t )) s"
grep -h -E 'KV cache size' "$ROOT/server.log" | tail -n 1 | sed 's/^.*\] /kv         /' | tee -a "$REP"
say ""

serve() { # tag extra-flags
  vllm bench serve --backend vllm --model "$MODEL" --port $PORT --dataset-name random \
    --random-input-len 100 --random-output-len 600 --num-prompts $N --request-rate inf --seed 0 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,99 \
    --save-result --save-detailed --result-dir "$ROOT" --result-filename "$1.json" $2 > "$ROOT/$1.log" 2>&1
}
say "Warm-up: 30 prompts, not counted."
vllm bench serve --backend vllm --model "$MODEL" --port $PORT --dataset-name random --random-input-len 100 \
  --random-output-len 600 --num-prompts 30 --seed 1 > "$ROOT/warmup.log" 2>&1
for tag in online-eos online-fixed; do
  t=$(date +%s)
  if [ $tag = online-eos ]; then serve $tag ""; else serve $tag "--ignore-eos"; fi
  if [ -s "$ROOT/$tag.json" ]; then say "ran $tag: ok, $(( $(date +%s) - t )) s"; else
    say "ran $tag: FAILED. Last lines:"; grep -v -E '^\s*$' "$ROOT/$tag.log" | tail -n 4 | cut -c1-200 | tee -a "$REP"; fi
done
kill $SPID 2>/dev/null
for i in $(seq 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
pkill -f "vllm serve" 2>/dev/null
for i in $(seq 60); do used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1); [ "${used:-0}" -lt 1500 ] 2>/dev/null && break; sleep 1; done
sleep 3
t=$(date +%s)
vllm bench throughput --model "$MODEL" --dataset-name random --random-input-len 100 --random-output-len 600 \
  --num-prompts $N --max-model-len 4096 --seed 0 --output-json "$ROOT/offline.json" > "$ROOT/offline.log" 2>&1
if [ -s "$ROOT/offline.json" ]; then say "ran offline: ok, $(( $(date +%s) - t )) s"; else
  say "ran offline: FAILED. Last lines:"; grep -v -E '^\s*$' "$ROOT/offline.log" | tail -n 4 | cut -c1-200 | tee -a "$REP"; fi
say ""

cat > "$ROOT/summary.py" <<'PY'
import json, statistics, sys
root, rate, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
def load(t):
    try: return json.load(open(f"{root}/{t}.json"))
    except Exception: return None
print("RESULTS (their page, R1-Distill-Qwen-7B: offline 5.96 req/s, 3,576.69 output tok/s; online 6.21 req/s, 3,344.91 output tok/s)")
for t in ["online-eos", "online-fixed"]:
    d = load(t)
    if not d:
        print(f"  {t}: no result"); continue
    outs = d.get("output_lens") or []
    per = d["total_output_tokens"] / max(1, d["completed"])
    short = sum(1 for o in outs if o < 600)
    line = f"  {t:<13} {d['request_throughput']:5.2f} req/s, {d['output_throughput']:8.2f} output tok/s, {d['completed']}/{n} ok, {d['duration']:.1f} s, {per:.0f} output tokens per request"
    print(line)
    if outs:
        print(f"                {short} of {len(outs)} answers shorter than 600 tokens; median {int(statistics.median(outs))}, shortest {min(outs)}")
    print(f"                first token p50 {d.get('median_ttft_ms', 0):,.0f} ms; cost per 1M output tokens ${rate / 3600 / d['output_throughput'] * 1e6:.3f} at ${rate}/h")
d = load("offline")
if d:
    rps = d.get("requests_per_second") or 0; tps = d.get("tokens_per_second") or 0; el = d.get("elapsed_time") or 0
    out = (n * 600 / el) if el else None
    print(f"  {'offline':<13} {rps:5.2f} req/s, {tps:8.2f} total tok/s, {el:.1f} s" + (f", ~{out:,.0f} output tok/s if every answer is 600 tokens (fixed length in this mode)" if out else ""))
else:
    print("  offline: no result")
PY
python3 "$ROOT/summary.py" "$ROOT" "$RATE" "$N" 2>> "$ROOT/run.out" | tee -a "$REP"
say ""
say "WHAT THIS DOES NOT TELL YOU"
say "  One GPU, one model, one run each. Their vLLM version and request rate are not stated; this uses the image's"
say "  vLLM and sends all requests at once. Offline output tok/s assumes fixed 600-token answers, as that mode generates."
say ""
if [ -d /vllm-workspace ]; then
  cp "$REP" /vllm-workspace/report-dbm.txt
  tar czf /tmp/dbm-files.tgz --warning=no-file-changed -C "$ROOT" . && mv /tmp/dbm-files.tgz /vllm-workspace/
  say "Files: /vllm-workspace/report-dbm.txt and /vllm-workspace/dbm-files.tgz"
fi
say "ALL DONE. Download report-dbm.txt and dbm-files.tgz. On a rented GPU, DESTROY the instance."
