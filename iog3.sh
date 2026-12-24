#!/usr/bin/env bash
# iog3.sh - Qvunex check of IOG-Foundation/llm-inference-benchmarks (io.net) on one GPU.
# Qvunex, Qaiser Mehdi, 20 Dec 2026. Their repo, their scripts, their parameters; nothing of theirs is edited.
#
# Question: in their tables, is requests/s at high QPS set by the GPU, or by how long the
# single longest request of a 200-prompt run takes?
#
# Run in the vast.ai Jupyter terminal of a vllm/vllm-openai:v0.8.5 instance (their vLLM version):
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/iog3.sh | bash -s -- RATE
# iog2 (24 Dec 2026): if the image's vLLM is not 0.8.5, installs vllm 0.8.5 (torch 2.6.0, transformers 4.51.1,
# their pins) in a separate venv and uses it for the server, the sample step and their client. Stops an earlier
# iog run still going on the same machine. Prints the last log lines when a step fails.
# iog3 (24 Dec 2026): the version check reads only the last line (vLLM 0.8.5 prints an INFO line on import,
# which made iog2 stop with 0.8.5 installed).
# RATE = dollars per hour for the rented GPU.
# 1. Rebuilds their ShareGPT sample (seed 42, their benchmark_dataset.py @ 4990a80) with the
#    DeepSeek-R1-Distill-Qwen tokenizer, checks its input total against their files (41,650),
#    and prints the longest requests in it (CPU only).
# 2. For every 1 x H100 row in their results/, prints how long the longest request needs on its
#    own at that run's median TPOT, next to the run's duration (arithmetic on their files).
# 3. Serves DeepSeek-R1-Distill-Qwen-1.5B with their flags and runs their run_benchmark.sh
#    parameters (benchmark_serving.py, ShareGPT, seed 42, goodput ttft:2000) at QPS 32 and 16,
#    with 200 prompts (their setting) and 1000 prompts, plus --save-detailed, reading /metrics
#    once a second. One discarded warm-up of 50 prompts first.
# When it prints ALL DONE, download report-iog.txt and iog-files.tgz from /vllm-workspace,
# then DESTROY the instance.

set -u
ROOT=${QVUNEX_OUT:-/workspace/iog}
mkdir -p "$ROOT" 2>/dev/null || ROOT="$HOME/qvunex-iog"
mkdir -p "$ROOT" || { echo "cannot create $ROOT; set QVUNEX_OUT"; exit 1; }
export QVUNEX_OUT="$ROOT"
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main

if [ "${IOG_INNER:-}" != "1" ]; then
  curl -sL "$RAW/iog3.sh" -o "$ROOT/iog3.sh"
  IOG_INNER=1 nohup bash "$ROOT/iog3.sh" "$@" > "$ROOT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $ROOT/report.txt)"
  sleep 3
  exec tail -n +1 -F "$ROOT/report.txt" 2>/dev/null
fi

RATE=${1:?usage: iog3.sh RATE}
for p in $(pgrep -f "iog.sh|iog2.sh|iog3.sh"); do [ "$p" != "$$" ] && [ "$p" != "$PPID" ] && kill "$p" 2>/dev/null; done
pkill -f benchmark_serving.py 2>/dev/null; pkill -f "vllm serve" 2>/dev/null; sleep 5
MODEL=${IOG_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
SIZES=${IOG_PROMPTS:-200 1000}
QPS=${IOG_QPS:-32 16}
IOGSHA=4990a807c6f1971edda635c18d98550059782eb8
SHAREGPT_URL=https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
DATA=${IOG_DATA:-$(dirname "$ROOT")/ShareGPT_V3_unfiltered_cleaned_split.json}
PORT=8000
REP=$ROOT/report.txt
: > "$REP"
say() { echo "$*" | tee -a "$REP"; }
if [ -z "${HF_HOME:-}" ] && [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0

say "QVUNEX - IOG llm-inference-benchmarks: GPU limit or run length?"
say "date_utc   $(date -u +%FT%TZ)"
say "gpu        $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
say "cpu        $(lscpu | sed -n 's/^Model name: *//p' | head -1), nproc $(nproc)"
say "vllm image $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)"
say "model      $MODEL"
say "price      \$$RATE per hour"
say "script     iog3.sh md5 $(md5sum "$ROOT/iog3.sh" | cut -c1-8)"
PY=python3; VLLM=vllm
if [ "$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)" != "0.8.5" ]; then
  V=$(dirname "$ROOT")/venv-vllm085
  if [ ! -x "$V/bin/vllm" ]; then
    t=$(date +%s)
    say "installing vllm 0.8.5 (their version) with torch 2.6.0 and transformers 4.51.1 in $V ..."
    PKGS="vllm==0.8.5 torch==2.6.0 transformers==4.51.1 datasets pandas"
    if command -v uv >/dev/null 2>&1; then
      uv venv -q --python 3.12 "$V" >> "$ROOT/run.out" 2>&1 && uv pip install -q --python "$V/bin/python" $PKGS >> "$ROOT/run.out" 2>&1
    else
      python3 -m venv "$V" >> "$ROOT/run.out" 2>&1 && "$V/bin/pip" install -q $PKGS >> "$ROOT/run.out" 2>&1
    fi
    say "install    $(( $(date +%s) - t )) s"
  fi
  PY=$V/bin/python; VLLM=$V/bin/vllm
fi
VV=$($PY -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)
say "vllm used  ${VV:-none}"
if [ "$VV" != "0.8.5" ]; then
  say "COULD NOT GET VLLM 0.8.5. Last log lines:"; tail -n 8 "$ROOT/run.out" | cut -c1-200 | tee -a "$REP"
  say "Stopping. DESTROY the instance."; exit 1
fi

if [ ! -d "$ROOT/repo/.git" ]; then
  git clone -q https://github.com/IOG-Foundation/llm-inference-benchmarks "$ROOT/repo" >> "$ROOT/run.out" 2>&1
fi
git -C "$ROOT/repo" checkout -q $IOGSHA >> "$ROOT/run.out" 2>&1
say "their repo IOG-Foundation/llm-inference-benchmarks @ $(git -C "$ROOT/repo" rev-parse --short HEAD 2>/dev/null)"
B=$ROOT/repo/scripts/benchmarks
[ -f "$B/benchmark_serving.py" ] || { say "their repo did not download; stopping"; exit 1; }

$PY -c 'import datasets, pandas' 2>/dev/null || $PY -m pip install -q datasets pandas >> "$ROOT/run.out" 2>&1
$PY -c 'import datasets, pandas' 2>/dev/null || { say "could not install datasets/pandas (needed by their benchmark_dataset.py); stopping"; exit 1; }

if [ ! -s "$DATA" ]; then
  t=$(date +%s)
  curl -sL "$SHAREGPT_URL" -o "$DATA.part" && mv "$DATA.part" "$DATA"
  say "sharegpt   downloaded in $(( $(date +%s) - t )) s"
fi
say "sharegpt   $(basename "$DATA"), md5 $(md5sum "$DATA" | cut -c1-8), $(stat -c %s "$DATA") bytes"
say ""

# ---------- 1 and 2: their sample and their H100 rows (CPU only) ----------
cat > "$ROOT/sample.py" <<'PY'
import glob, json, statistics, sys
bdir, data, model, root = sys.argv[1:5]
sys.path.insert(0, bdir)
from benchmark_dataset import ShareGPTDataset
from vllm.transformers_utils.tokenizer import get_tokenizer
tok = get_tokenizer(model, tokenizer_mode="auto", trust_remote_code=False)
s = ShareGPTDataset(random_seed=42, dataset_path=data).sample(tokenizer=tok, num_requests=1000)
first = s[:200]
inp = sum(r.prompt_len for r in first)
outs = [r.expected_output_len for r in first]
print("THEIR SAMPLE (seed 42, first 200 ShareGPT requests, as their run_benchmark.sh builds it)")
print(f"  input tokens  {inp:,} (their Qwen-tokenizer files report 41,650: {'MATCH' if inp == 41650 else 'DIFFERENT'})")
print(f"  output tokens asked (max_tokens) {sum(outs):,} in total; their runs generated 43,3xx-43,6xx")
srt = sorted(outs, reverse=True)
print(f"  longest outputs asked: {', '.join(str(x) for x in srt[:5])} tokens; median {int(statistics.median(outs))}")
L = srt[0]
json.dump({"max_out": L, "outs": outs, "input_total": inp}, open(f"{root}/sample.json", "w"))
print("")
print("THEIR 1 x H100 ROWS: how long the longest request needs on its own")
print("  floor = TTFT p50 + longest output x TPOT p50 (one request cannot finish faster than its own decode)")
rows = []
for f in sorted(glob.glob(f"{bdir}/../../results/*1xNVIDIA-H100*.json")):
    for line in open(f):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        if d.get("num_prompts") != 200 or d.get("total_input_tokens") != 41650:
            continue
        floor = (d["p50_ttft_ms"] + L * d["p50_tpot_ms"]) / 1000
        rows.append((d["model_id"].split("/")[-1], d["request_rate"], d["duration"], floor, d["request_throughput"]))
seen = set()
for m, q, dur, floor, rps in sorted(rows, key=lambda r: (r[0], r[1])):
    if (m, q) in seen:
        continue
    seen.add((m, q))
    print(f"  {m:<30} QPS {q:>4.0f}: run {dur:6.1f} s, arrivals end ~{200 / q:5.1f} s, longest request alone ~{floor:5.1f} s, {rps:5.2f} req/s")
print("  (only rows that used the same Qwen tokenizer, input total 41,650)")
PY
rm -f "$ROOT/sample.json"
$PY "$ROOT/sample.py" "$B" "$DATA" "$MODEL" "$ROOT" 2> "$ROOT/sample.err" | tee -a "$REP"
if [ ! -s "$ROOT/sample.json" ]; then
  say "SAMPLE STEP FAILED; the GPU runs below still go ahead. Last error lines:"
  grep -v -E '^\s*$' "$ROOT/sample.err" | tail -n 6 | cut -c1-200 | tee -a "$REP"
fi
say ""

# ---------- 3: their client on our GPU ----------
t=$(date +%s)
$PY - "$MODEL" <<'PY' >> "$ROOT/run.out" 2>&1
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
PY
say "download   $(( $(date +%s) - t )) s"
[ -d /vllm-workspace ] && pkill -f "vllm serve" 2>/dev/null && sleep 5
t=$(date +%s)
nohup $VLLM serve "$MODEL" --port $PORT --disable-log-requests --dtype float16 --tensor-parallel-size 1 > "$ROOT/server.log" 2>&1 &
SPID=$!
until curl -sf --noproxy "*" "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
  if ! kill -0 $SPID 2>/dev/null; then
    say "SERVER FAILED TO START. Last log lines:"
    grep -v -E '^\s*$' "$ROOT/server.log" | tail -n 15 | cut -c1-300 | tee -a "$REP"
    exit 1
  fi
  sleep 1
done
say "server     vllm $VV serve $MODEL --disable-log-requests --dtype float16 --tensor-parallel-size 1 (their flags)"
say "start-up   $(( $(date +%s) - t )) s"
grep -h -E 'KV cache size|# GPU blocks|Maximum concurrency' "$ROOT/server.log" | tail -n 2 | sed 's/^.*\] /kv         /' | tee -a "$REP"
say ""

sampler() { # file ; one line per second: unix-time running waiting kv-use preemptions-total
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
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '-')
bench() { # prompts qps tag
  local f=$ROOT/$3.json
  ( cd "$B" && $PY benchmark_serving.py --backend vllm --model "$MODEL" --dataset-name sharegpt \
      --dataset-path "$DATA" --save-result --save-detailed --metric-percentiles 50,90,95,99,100 --seed 42 \
      --goodput ttft:2000 --metadata gpu_name=$GPU_NAME gpu_count=1 --num-prompts $1 \
      --result-dir "$ROOT" --result-filename "$3.json" --request-rate $2 --tokenizer-mode auto --port $PORT ) \
      > "$ROOT/$3.log" 2>&1
}
say "Warm-up: 50 prompts at QPS 32, not counted."
bench 50 32 warmup
for n in $SIZES; do
  for q in $QPS; do
    tag=n$n-q$q
    sampler "$ROOT/m-$tag.txt" & SMP=$!
    bench $n $q $tag
    sleep 2; kill $SMP 2>/dev/null; wait $SMP 2>/dev/null
    if [ -s "$ROOT/$tag.json" ]; then say "ran $tag: ok"; else
      say "ran $tag: FAILED. Last lines:"; grep -v -E '^\s*$' "$ROOT/$tag.log" | tail -n 4 | cut -c1-200 | tee -a "$REP"; fi
  done
done
say ""

cat > "$ROOT/summary.py" <<'PY'
import json, os, sys
root, rate, sizes, qps = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(), sys.argv[4].split()
def num(x):
    try: return float(x)
    except Exception: return None
print("RESULTS (their client, their parameters; 1 GPU)")
print("  cost per 1M = price / (total tokens per second), input + output counted, as in their README")
for n in sizes:
    for q in qps:
        tag = f"n{n}-q{q}"
        try:
            d = json.load(open(f"{root}/{tag}.json"))
        except Exception:
            print(f"  {tag}: no result"); continue
        e2e = [(t + sum(i)) if t else 0.0 for t, i in zip(d.get("ttfts", []), d.get("itls", []))]
        lo = max(range(len(e2e)), key=lambda i: e2e[i]) if e2e else None
        smp = []
        if os.path.exists(f"{root}/m-{tag}.txt"):
            for line in open(f"{root}/m-{tag}.txt"):
                p = line.split()
                if len(p) == 5:
                    smp.append([num(p[0])] + [num(x) for x in p[1:]])
        busy = [s for s in smp if s[1] is not None and s[1] > 0]
        tail = None
        if busy:
            t_end = busy[-1][0]
            many = [s for s in busy if s[1] > 2]
            tail = t_end - many[-1][0] if many else t_end - busy[0][0]
        pre = [s[4] for s in smp if s[4] is not None]
        kv = [s[3] for s in smp if s[3] is not None]
        tps = d["total_token_throughput"]
        print(f"  {n:>4} prompts, QPS {q:>2}: {d['duration']:6.1f} s, {d['completed']}/{n} ok, {d['request_throughput']:5.2f} req/s, "
              f"{tps:7.0f} tok/s total, TTFT p99 {d['p99_ttft_ms']:7.0f} ms, TPOT p50 {d['median_tpot_ms']:5.1f} ms")
        if lo is not None:
            print(f"        longest request {e2e[lo]:5.1f} s ({d['output_lens'][lo]} output tokens) = {100 * e2e[lo] / d['duration']:.0f}% of the run; "
                  f"arrivals end ~{int(n) / float(q):5.1f} s")
        print(f"        last {tail:5.1f} s of the run had 2 or fewer requests running" if tail is not None else "        running count: not sampled")
        print(f"        preemptions {(pre[-1] - pre[0]) if len(pre) > 1 else 'unknown'}, KV use peak {max(kv) * 100:.0f}%" if kv else "        KV use: unknown")
        print(f"        cost per 1M tokens: ${rate / 3600 / tps * 1e6:.3f} at ${rate}/h, ${0.25 / 3600 / tps * 1e6:.3f} at their $0.25/h")
PY
$PY "$ROOT/summary.py" "$ROOT" "$RATE" "$SIZES" "$QPS" 2>> "$ROOT/run.out" | tee -a "$REP"
say ""
say "WHAT THIS DOES NOT TELL YOU"
say "  One GPU, one small model, one run per cell. Their H100 rows are not re-run here; part 2 is"
say "  arithmetic on their own files. requests/s = completed / duration, as their script defines it."
say ""
kill $SPID 2>/dev/null; sleep 3; pkill -f "vllm serve" 2>/dev/null
if [ -d /vllm-workspace ]; then
  cp "$REP" /vllm-workspace/report-iog.txt
  tar czf /tmp/iog-files.tgz --warning=no-file-changed --exclude=repo -C "$ROOT" . && mv /tmp/iog-files.tgz /vllm-workspace/
  say "Files: /vllm-workspace/report-iog.txt and /vllm-workspace/iog-files.tgz"
fi
say "ALL DONE. Download report-iog.txt and iog-files.tgz. On a rented GPU, DESTROY the instance."
