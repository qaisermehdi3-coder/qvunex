#!/usr/bin/env bash
# fg.sh - run FastGPU's own timing script (time_serving.py, founden-bot/llm-serving-gpu-benchmarks) on a card
# missing from their table, and read vLLM's /metrics once a second alongside it (running, waiting, KV use,
# preemptions), which their script does not record. Qvunex, Qaiser Mehdi, 28 Dec 2026.
#
# Run in the vast.ai Jupyter terminal of an instance whose image is FastGPU's vLLM build
# (vllm/vllm-openai:nightly-22b45754ab824e0c46dd482731087a3fb8adef4f):
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/fg.sh | bash -s -- RATE
# RATE = dollars per hour for the rented GPU. Models: Qwen/Qwen3-8B-FP8 and openai/gpt-oss-20b at 1/16/64/256
# users, exactly as their script runs them (1,024 in / 512 out, --ignore-eos, max-model-len 4096, prefix cache off).
# When it prints ALL DONE, download report-fg.txt and fg-files.tgz from /vllm-workspace, then DESTROY the instance.

set -u
ROOT=/root/fg
mkdir -p "$ROOT" || { echo "cannot create $ROOT"; exit 1; }
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main
THEIRS=https://raw.githubusercontent.com/founden-bot/llm-serving-gpu-benchmarks/main/time_serving.py

if [ "${FG_INNER:-}" != "1" ]; then
  curl -sL "$RAW/fg.sh" -o "$ROOT/fg.sh"
  : > "$ROOT/report.txt"
  FG_INNER=1 nohup bash "$ROOT/fg.sh" "$@" > "$ROOT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $ROOT/report.txt)"
  echo "This terminal now only shows the report. To type anything else, open a new terminal."
  sleep 3
  exec tail -n +1 -F "$ROOT/report.txt" 2>/dev/null
fi

RATE=${1:?usage: fg.sh RATE}
MODELS=${FG_MODELS:-'[["Qwen/Qwen3-8B-FP8", [], [1, 16, 64, 256]], ["openai/gpt-oss-20b", [], [1, 16, 64, 256]]]'}
REP=$ROOT/report.txt
say() { echo "$*" | tee -a "$REP"; }
if [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; fi
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0

VV=$(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null | tail -n 1)
say "QVUNEX - FASTGPU'S OWN TIMING SCRIPT ON A MISSING CARD, WITH /metrics"
say "date_utc   $(date -u +%FT%TZ)"
say "gpu        $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1)"
say "cpu        $(lscpu | sed -n 's/^Model name: *//p' | head -1), nproc $(nproc)"
say "vllm       ${VV:-unknown}   (FastGPU's table: 0.36.0rc1)"
say "price      \$$RATE per hour"
say "script     fg.sh md5 $(md5sum "$ROOT/fg.sh" | cut -c1-8)"
if [ -z "$VV" ]; then say "vLLM does not import on this image; stopping. DESTROY the instance."; exit 1; fi

curl -sL "$THEIRS" -o "$ROOT/time_serving.py"
if ! grep -q "vllm" "$ROOT/time_serving.py" 2>/dev/null; then say "could not download time_serving.py; stopping. DESTROY the instance."; exit 1; fi
say "theirs     time_serving.py md5 $(md5sum "$ROOT/time_serving.py" | cut -c1-8), $(wc -l < "$ROOT/time_serving.py") lines"
say "models     $MODELS"
say ""

sampler() { # one line a second: unix-time running waiting kv-use preemptions-total (NA while no server)
  while :; do
    m=$(curl -s -m 2 --noproxy "*" "http://127.0.0.1:8100/metrics")
    r=$(echo "$m" | grep -E '^vllm:num_requests_running' | head -1 | awk '{print $NF}')
    w=$(echo "$m" | grep -E '^vllm:num_requests_waiting' | head -1 | awk '{print $NF}')
    k=$(echo "$m" | grep -E '^vllm:(gpu|kv)_cache_usage_perc' | head -1 | awk '{print $NF}')
    p=$(echo "$m" | grep -E '^vllm:num_preemptions_total' | head -1 | awk '{print $NF}')
    echo "$(date +%s.%N | cut -c1-14) ${r:-NA} ${w:-NA} ${k:-NA} ${p:-NA}" >> "$ROOT/metrics.txt"
    sleep 1
  done
}
sampler & SMP=$!
say "Running their script now. It downloads each model, starts vLLM on port 8100 and times every load."
t=$(date +%s)
(cd /root && python3 "$ROOT/time_serving.py" "$MODELS") > "$ROOT/theirs.out" 2>&1
RC=$?
kill $SMP 2>/dev/null; wait $SMP 2>/dev/null
say "their script exit $RC after $(( $(date +%s) - t )) s"
say ""

cat > "$ROOT/summary.py" <<'PY'
import json, os, sys, glob
root, rate = sys.argv[1], float(sys.argv[2])
smp = []
for line in open(f"{root}/metrics.txt"):
    p = line.split()
    if len(p) != 5: continue
    try: t = float(p[0])
    except Exception: continue
    v = []
    for x in p[1:]:
        try: v.append(float(x))
        except Exception: v.append(None)
    smp.append([t] + v)
f = lambda x, n=0: "unknown" if x is None else f"{x:,.{n}f}"
print("RESULTS (their script's numbers; /metrics read once a second by this script)")
rows = []
try:
    for line in open("/root/out/results.jsonl"):
        try: rows.append(json.loads(line))
        except Exception: pass
except Exception:
    print("  no /root/out/results.jsonl"); sys.exit()
for r in rows:
    if "error" in r: print(f"  {r.get('model')}: ERROR {str(r.get('error'))[:200]}")
    if "skipped" in r: print(f"  {r.get('model')} {r.get('users')} users: skipped by their script (reached {r.get('reached_tok_s')} tok/s)")
for b in sorted(glob.glob("/root/out/bench/**/*.json", recursive=True), key=os.path.getmtime):
    try: d = json.load(open(b))
    except Exception: continue
    end = os.path.getmtime(b); dur = d.get("duration") or 0
    win = [s for s in smp if end - dur - 1 <= s[0] <= end + 1]
    col = lambda i: [s[i] for s in win if s[i] is not None]
    run, wait, kv, pre = col(1), col(2), col(3), col(4)
    out = d.get("output_throughput")
    print(f"  {os.path.relpath(b, '/root/out/bench')}: {f(out)} output tok/s, {d.get('completed')}/{d.get('num_prompts', '?')} ok, {f(dur, 1)} s")
    print(f"      first token p50 {f(d.get('median_ttft_ms'))} ms, p99 {f(d.get('p99_ttft_ms'))} ms; per token p50 {f(d.get('median_tpot_ms'), 1)} ms")
    print(f"      /metrics: running max {f(max(run) if run else None)}, waiting max {f(max(wait) if wait else None)}, "
          f"KV peak {f(max(kv) * 100 if kv else None)}%, preemptions {f(pre[-1] - pre[0] if len(pre) > 1 else None)} ({len(win)} samples)")
    if out: print(f"      cost per 1M output tokens: ${rate / 3600 / out * 1e6:.3f} at ${rate}/h")
for r in rows:
    if "note" in r: print(f"  KV note {r.get('model')}: {str(r.get('note'))[:300]}")
PY
python3 "$ROOT/summary.py" "$ROOT" "$RATE" 2>&1 | tee -a "$REP"
say ""
cp /root/out/results.jsonl "$ROOT/" 2>/dev/null
cp -r /root/out/bench "$ROOT/" 2>/dev/null
cp /root/out/serve-*.log "$ROOT/" 2>/dev/null
(cd "$ROOT" && tar czf fg-files.tgz results.jsonl bench metrics.txt theirs.out run.out serve-*.log time_serving.py fg.sh summary.py report.txt 2>/dev/null)
DST=/vllm-workspace; [ -d "$DST" ] && [ -w "$DST" ] || DST=/workspace
cp "$REP" "$DST/report-fg.txt"; cp "$ROOT/fg-files.tgz" "$DST/"
say "files      $DST/report-fg.txt ($(wc -c < "$DST/report-fg.txt") bytes), $DST/fg-files.tgz ($(wc -c < "$DST/fg-files.tgz") bytes)"
say "ALL DONE. Download both files, check their sizes, then DESTROY the instance."
