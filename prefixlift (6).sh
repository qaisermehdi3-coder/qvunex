#!/usr/bin/env bash
# Qvunex: how much does a repeated prompt lift vLLM throughput? Prepared 8 Dec 2026,
# v3 11 Dec 2026 (cache-off arm, suggested by Abdullah Naseer on dev.to).
# v4 12 Dec 2026: KV cache use sampled once a second during every run (kv-TAG.txt),
# reported as peak and mean while requests ran (also asked for by Abdullah).
# v5 12 Dec 2026: adds median, p95 and the share of samples at or above 90%, so a brief
# spike can be told apart from sitting near full for most of the run.
# v6 12 Dec 2026: the per-second file also records vllm:num_preemptions_total, so a
# second where KV is near full can be checked for preemptions (asked by Abdullah Naseer).
# v7 13 Dec 2026: (1) one warm restart before any measured run, so every arm uses the same
# KV pool (in v6 the first start had 44,688 KV tokens and the restarted cache-off server
# 51,168; vLLM issue #54122). (2) Separate level lists per arm, so the knee where
# preemptions start can be found for each (unique 8-32, repeated prompt up to 64; knee
# sweep suggested by Jax Sinclair on dev.to). (3) A summary at the end: the first level
# with preemptions per arm, and repeated/unique peak KV in tokens at the shared levels.
# v8 14 Dec 2026: a middle arm (p-N, suggested by Qingfeng on dev.to): every request starts
# with the same long text and ends with its own short unique tail, the way a shared system
# prompt plus a different user question looks to the prefix cache.
# v9 20 Dec 2026 (asked by Qingfeng on dev.to): the KV pool of every measured server start is
# checked against the first measured start; a mismatch skips that arm instead of mixing pools
# (PL_POOL_STRICT=0 only warns). PL_ARM_RESTART=1 runs each arm on its own fresh server (arm by
# arm, a restart before each), so no arm inherits another arm's cache; default 0 keeps the
# v8 order (levels interleaved on one server).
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
# Requests at once, per arm: PL_LEVELS_U (unique prompts, default "8 12 16 20 24 28 32"),
# PL_LEVELS_S (one prompt repeated, cache on, default "8 12 16 20 24 28 32 48 56 64"),
# PL_LEVELS_O (cache-off arm, default same as PL_LEVELS_U), PL_LEVELS_P (shared head +
# unique tail, default same as PL_LEVELS_S; PL_LEVELS_P=none skips it), PL_TAIL = words in
# the unique tail (default 25). PL_LEVELS, if set, is used for all four (v6 behaviour). The last unique level is repeated in the other order.
# PL_CACHEOFF = 1 (default) adds a third arm: the server is restarted with
# --no-enable-prefix-caching and one fixed prompt is repeated again at every
# level (o-N), so "identical prompt" and "warm cache" can be told apart.
# PL_CACHEOFF=0 skips it. PL_WARM = 1 (default) restarts the server once before
# measuring, so every arm runs on the same KV pool; PL_WARM=0 skips it.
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
LEV_U=${PL_LEVELS:-${PL_LEVELS_U:-8 12 16 20 24 28 32}}
LEV_S=${PL_LEVELS:-${PL_LEVELS_S:-8 12 16 20 24 28 32 48 56 64}}
LEV_O=${PL_LEVELS:-${PL_LEVELS_O:-$LEV_U}}
LEV_P=${PL_LEVELS:-${PL_LEVELS_P:-$LEV_S}}
[ "$LEV_P" = none ] && LEV_P=""
TAIL=${PL_TAIL:-25}
LEVELS=$(printf '%s\n' $LEV_U $LEV_S $LEV_P | sort -n | uniq | tr '\n' ' ' | sed 's/ $//')
LAST=${LEV_U##* }
WARM=${PL_WARM:-1}
STRICT=${PL_POOL_STRICT:-1}
ARMRESTART=${PL_ARM_RESTART:-0}
inlist() { case " $2 " in *" $1 "*) return 0;; esac; return 1; }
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
say "load       --input-words $WORDS, --max-tokens $MAXTOK, temperature 0,"
say "           levels unique: $LEV_U; repeated: $LEV_S; cache-off: $([ "$CACHEOFF" = 1 ] && echo "$LEV_O" || echo skipped)"
say "           shared head + unique tail (p-N): ${LEV_P:-skipped}; tail $TAIL words, head $(( WORDS - TAIL )) words"
say "           requests per level max(16, 2 x level), 4 warm-up requests excluded"
say "warm       $([ "$WARM" = 1 ] && echo "yes: server started, stopped and started again before any run (same KV pool for every arm)" || echo "skipped (PL_WARM=0)")"
say "pool check $([ "$STRICT" = 1 ] && echo "strict: a measured start with a different KV pool skips its arm" || echo "warn only (PL_POOL_STRICT=0)")"
say "order      $([ "$ARMRESTART" = 1 ] && echo "arm by arm, fresh server before each arm (PL_ARM_RESTART=1)" || echo "levels interleaved on one server")"
say "kv sample  vllm:kv_cache_usage_perc and running/waiting read from /metrics once a second during each run"
say "cache-off  $([ "$CACHEOFF" = 1 ] && echo "yes: one prompt repeated with --no-enable-prefix-caching (o-N)" || echo "skipped (PL_CACHEOFF=0)")"
say ""

# "same" mode: the shipped client with prompt() replaced by one fixed prompt
# "mixed" mode: one long shared head (the same text for every request) followed by a short
# tail that is different for every request, so the head can be reused and the tail cannot
cat > "$ROOT/mixed.py" <<'PY'
import random, sys, uuid
sys.path.insert(0, sys.argv[1])
import benchmark
words, tail = int(sys.argv[2]), int(sys.argv[3])
filler = 'computing history GPUs transformers memory scheduling inference latency throughput science systems'.split()
rng = random.Random(7)
head = 'Reference notes for every answer:\n' + ' '.join(rng.choice(filler) for _ in range(max(0, words - tail)))
def mixed(_words):
    r = random.Random()
    t = ' '.join(r.choice(filler) for _ in range(tail))
    return f'{head}\nRequest {uuid.uuid4()}.\n{t}\nWrite a detailed explanation of transformer inference.'
benchmark.prompt = mixed
sys.argv = ["benchmark.py"] + sys.argv[4:]
raise SystemExit(benchmark.main())
PY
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
kvsize() { grep -h -o -E 'GPU KV cache size: [0-9,]+ tokens' "$1" 2>/dev/null | tail -n 1 | grep -o -E '[0-9,]+' | tr -d ','; }
pool_ok() { # log label ; 0 = same pool as the first measured start (or check impossible), 1 = mismatch
  local k; k=$(kvsize "$1")
  if [ -z "$POOL" ] || [ -z "$k" ]; then say "pool check $2: unknown (no KV size line), not asserted"; return 0; fi
  if [ "$k" = "$POOL" ]; then say "pool check $2: $k tokens = $POOL, OK"; return 0; fi
  say "POOL MISMATCH $2: $k tokens vs $POOL on the first measured start"
  [ "$STRICT" = 1 ] && return 1
  say "  (PL_POOL_STRICT=0: running it anyway; compare with care)"; return 0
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
if [ "$WARM" = 1 ]; then
  say "First start (not measured; vLLM compiles and caches here):"
  start_server "$ROOT/server-first.log" "$EXTRA" || exit 1
  stop_server
  say "Warm restart (every measured run below uses this server or one started the same way):"
fi
start_server "$ROOT/server.log" "$EXTRA" || exit 1
POOL=$(kvsize "$ROOT/server.log")
say "pool       ${POOL:-unknown} tokens on the first measured start; later measured starts must match"
say ""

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
  if [ "$m" = mixed ]; then
    python3 "$ROOT/mixed.py" "$ROOT" $WORDS $TAIL --url $URL --model "$MODEL" --concurrency $c --requests $n --input-words $WORDS --max-tokens $MAXTOK --output "$ROOT/$tag.json" >> "$ROOT/run.out" 2>&1
  elif [ "$m" = unique ]; then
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

if [ "$ARMRESTART" = 1 ]; then
  say "Arm by arm, a fresh server before each arm (u-N, then s-N, then p-N):"
  for arm in u s p; do
    case $arm in u) lv=$LEV_U; m=unique;; s) lv=$LEV_S; m=same;; p) lv=$LEV_P; m=mixed;; esac
    [ -z "$lv" ] && continue
    stop_server
    if ! start_server "$ROOT/server-$arm.log" "$EXTRA"; then say "Arm $arm skipped: the server did not start."; continue; fi
    if ! pool_ok "$ROOT/server-$arm.log" "arm $arm"; then say "Arm $arm skipped (pool mismatch)."; say ""; continue; fi
    for c in $lv; do phase $m $c $arm-$c; done
    say ""
  done
  say "Repeat at $LAST on a fresh server, other order, to see run-to-run noise:"
  stop_server
  if start_server "$ROOT/server-repeat.log" "$EXTRA" && pool_ok "$ROOT/server-repeat.log" "repeat"; then
    phase same $LAST s-${LAST}b; phase unique $LAST u-${LAST}b
  else
    say "Repeat skipped."
  fi
  say ""
else
  say "Per level: unique prompts, then the same prompt repeated, then shared head + unique tail (u-N, s-N, p-N)."
  for c in $LEVELS; do
    inlist $c "$LEV_U" && phase unique $c u-$c
    inlist $c "$LEV_S" && phase same $c s-$c
    [ -n "$LEV_P" ] && inlist $c "$LEV_P" && phase mixed $c p-$c
  done
  say ""
  say "Repeat at $LAST, other order, to see run-to-run noise:"
  phase same $LAST s-${LAST}b; phase unique $LAST u-${LAST}b
  say ""
fi
if [ "$CACHEOFF" = 1 ]; then
  say "Cache-off arm: server restarted with --no-enable-prefix-caching, one fixed prompt"
  say "repeated as in the s-N runs, every level (o-N). Compare o-N with s-N for the cache effect and"
  say "with u-N for the effect of an identical prompt alone."
  stop_server
  if start_server "$ROOT/server-cacheoff.log" "$EXTRA --no-enable-prefix-caching" && pool_ok "$ROOT/server-cacheoff.log" "cache-off"; then
    CACHE_STATE=off
    for c in $LEV_O; do phase same $c o-$c; done
    CACHE_STATE=on
    say ""
  else
    say "Cache-off arm skipped: the server did not start with --no-enable-prefix-caching, or its pool did not match."
    say ""
  fi
fi
if [ "$WORDS" = 160 ] && [ "$MAXTOK" = 256 ]; then
  say "For reference, spheronai/gpu-benchmarks rows 238-242 (Llama-3.1-8B-Instruct,"
  say "RTX 4090, vLLM managed default, same prompt, 220 in / 256 out, 21 Nov 2026):"
  say "  1: 53.1, 4: 205.3, 8: 406.8, 16: 792.0, 32: 1,421.7 output tok/s"
  say ""
fi
cat > "$ROOT/summary.py" <<'PY'
import csv, glob, os, re, sys
# Qvunex prefixlift v7 summary. Reads the files one run left in a folder:
# m-TAG-before/after.txt (/metrics snapshots), kv-TAG.txt (per-second samples),
# server.log / server-cacheoff.log (KV pool size). Unknown stays unknown, never 0.
d = sys.argv[1]

def ctr(p, name):
    try:
        for l in open(p):
            if l.startswith(name + "{"):
                return float(l.rsplit(" ", 1)[1])
    except OSError:
        pass
    return None

def pool(log):
    try:
        m = re.findall(r"GPU KV cache size: ([\d,]+) tokens", open(log).read())
        return int(m[-1].replace(",", "")) if m else None
    except OSError:
        return None

def peak(tag):
    s = {}
    try:
        for l in open(f"{d}/kv-{tag}.txt"):
            p = l.split()
            if len(p) < 3:
                continue
            try:
                v = float(p[-1])
            except ValueError:
                continue
            s.setdefault(p[0], {}).setdefault(p[1].split("{")[0], []).append(v)
    except OSError:
        return None
    kv = [sum(x["vllm:kv_cache_usage_perc"]) / len(x["vllm:kv_cache_usage_perc"])
          for x in s.values()
          if x.get("vllm:kv_cache_usage_perc") and sum(x.get("vllm:num_requests_running", [0])) > 0]
    return max(kv) if kv else None

def pre(tag):
    a = ctr(f"{d}/m-{tag}-before.txt", "vllm:num_preemptions_total")
    b = ctr(f"{d}/m-{tag}-after.txt", "vllm:num_preemptions_total")
    return None if a is None or b is None else int(b - a)

arm_log = lambda a: f"{d}/server-{a}.log" if os.path.exists(f"{d}/server-{a}.log") else f"{d}/server.log"
pools = {"u": pool(arm_log("u")), "s": pool(arm_log("s")), "p": pool(arm_log("p")), "o": pool(f"{d}/server-cacheoff.log")}
names = {"u": "unique prompts", "s": "one prompt repeated, cache on", "p": "shared head + unique tail, cache on", "o": "one prompt repeated, cache off"}
rows = {}
for f in glob.glob(f"{d}/m-*-after.txt"):
    m = re.fullmatch(r"m-([usop])-(\d+)-after\.txt", os.path.basename(f))
    if m:
        arm, n = m.group(1), int(m.group(2))
        tag = f"{arm}-{n}"
        pk = peak(tag)
        tok = None if pk is None or pools[arm] is None else round(pk * pools[arm])
        rows[(arm, n)] = dict(tag=tag, arm=arm, level=n, pool_tokens=pools[arm],
                              kv_peak_pct=None if pk is None else round(100 * pk, 1),
                              kv_peak_tokens=tok, preemptions=pre(tag))

fmt = lambda x: "unknown" if x is None else f"{x:,}"
print("SUMMARY")
print("KV pool: unique " + fmt(pools["u"]) + ", repeated " + fmt(pools["s"]) + ", shared head " + fmt(pools["p"]) + ", cache-off " + fmt(pools["o"]) + " tokens")
for arm in "uspo":
    lv = sorted(n for (a, n) in rows if a == arm)
    if not lv:
        continue
    print(f"  {names[arm]}:")
    for n in lv:
        r = rows[(arm, n)]
        pk = "unknown" if r["kv_peak_pct"] is None else f'{r["kv_peak_pct"]}%'
        print(f"    {n:>3} at once: KV peak {pk} = {fmt(r['kv_peak_tokens'])} tokens, preemptions {fmt(r['preemptions'])}")
    known = [n for n in lv if rows[(arm, n)]["preemptions"] is not None]
    zero = [n for n in known if rows[(arm, n)]["preemptions"] == 0]
    first = [n for n in known if rows[(arm, n)]["preemptions"] > 0]
    knee = (f"no preemptions up to {max(zero) if zero else 'none'}; " if zero else "") + \
           (f"first preemptions at {min(first)}" if first else "no preemptions at any level run")
    if len(known) < len(lv):
        knee += f" ({len(lv) - len(known)} level(s) unknown)"
    print(f"    knee: {knee}")
for other, label in (("s", "repeated"), ("p", "shared head")):
  common = sorted(n for (a, n) in rows if a == "u" and (other, n) in rows)
  if common:
    print(f"  {label}/unique KV peak in tokens, same server, levels where neither preempted:")
    for n in common:
        u, s = rows[("u", n)], rows[(other, n)]
        if u["preemptions"] != 0 or s["preemptions"] != 0:
            why = "unknown preemptions" if None in (u["preemptions"], s["preemptions"]) else "preempted, not comparable"
            print(f"    {n:>3}: {why}")
        elif None in (u["kv_peak_tokens"], s["kv_peak_tokens"]):
            print(f"    {n:>3}: unknown")
        else:
            print(f"    {n:>3}: {s['kv_peak_tokens']:,} / {u['kv_peak_tokens']:,} = {s['kv_peak_tokens'] / u['kv_peak_tokens']:.3f}")
with open(f"{d}/summary.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["tag", "arm", "level", "pool_tokens", "kv_peak_pct", "kv_peak_tokens", "preemptions"])
    w.writeheader()
    for k in sorted(rows):
        w.writerow({k2: ("" if v is None else v) for k2, v in rows[k].items()})
print("  (summary.csv has the same rows; blank = unknown)")
PY
python3 "$ROOT/summary.py" "$ROOT" 2>> "$ROOT/run.out" | tee -a "$REP"
say ""
say "WHAT THIS DOES NOT TELL YOU"
say "  One GPU, one model, one run per level (plus one repeat at $LAST). Prompt length"
say "  is set in words; the real token count per prompt is printed above."
[ "$CACHEOFF" = 1 ] && say "  The cache-off arm runs on a restarted server, after the other runs."
say "  The knee is the first level run with preemptions; the real knee can sit anywhere between"
say "  the last level without and the first level with preemptions."
say ""
stop_server
if [ -d /vllm-workspace ]; then
  cp "$REP" /vllm-workspace/report-prefixlift.txt
  tar czf /tmp/prefixlift-files.tgz --warning=no-file-changed -C "$ROOT" . && mv /tmp/prefixlift-files.tgz /vllm-workspace/
  say "Files: /vllm-workspace/report-prefixlift.txt and /vllm-workspace/prefixlift-files.tgz"
fi
say "ALL DONE. Download report-prefixlift.txt and prefixlift-files.tgz. On a rented GPU, DESTROY the instance."
