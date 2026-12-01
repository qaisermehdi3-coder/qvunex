#!/usr/bin/env bash
# Qvunex datacenter tier sweep (A100 / H100). Prepared 1 Dec 2026.
#
#   curl -sL https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main/run_dc.sh | bash -s -- CARD RATE
#
# CARD is one of:
#   a100-40-pcie   1 GPU : Qwen2.5 1.5B and 7B
#   h100-pcie      1 GPU : Qwen2.5 1.5B and 7B
#   a100-80-sxm4   4 GPUs: 1.5B and 7B on GPU 0, then Qwen2.5-72B on all 4 (tensor parallel 4)
#   h100-sxm5      4 GPUs: same as a100-80-sxm4
# RATE is the dollars per hour shown on vast.ai for the whole machine.
#
# Conditions (same for every card): vLLM from the image, prefix caching off,
# CUDA graphs on, batch 1, 8, 32, 128, 3 repeats, max_model_len 1024,
# dtype auto (the model's own precision; the exact one vLLM used is saved
# from its log), every prompt with a unique prefix, ignore_eos with a fixed
# 128 output tokens. Saved for each card: nvidia-smi -q -d POWER,CLOCK,
# nvidia-smi topo -m (GPU interconnect), CPU, RAM, disk, and every run's full
# vLLM log (KV cache size, dtype).
#
# When it prints ALL DONE, download report-dc-CARD.txt and dc-CARD-files.tgz,
# then DESTROY the instance. 4-GPU machines cost several dollars an hour.

set -u
CARD=${1:-}
RATE=${2:-}
case "$CARD" in
  a100-40-pcie|h100-pcie) NGPU=1; WANT=$([ "$CARD" = a100-40-pcie ] && echo "A100" || echo "H100") ;;
  a100-80-sxm4|h100-sxm5) NGPU=4; WANT=$([ "$CARD" = a100-80-sxm4 ] && echo "A100" || echo "H100") ;;
  *) echo "usage: run_dc.sh CARD RATE   (CARD: a100-40-pcie, h100-pcie, a100-80-sxm4, h100-sxm5)"; exit 1 ;;
esac
[ -n "$RATE" ] || { echo "usage: run_dc.sh CARD RATE   (RATE: dollars per hour, e.g. 1.20)"; exit 1; }

if [ -n "${QVUNEX_OUT:-}" ]; then OUT=$QVUNEX_OUT
elif [ -d /workspace ] && [ -w /workspace ]; then OUT=/workspace/dc-$CARD
else OUT="$HOME/qvunex-dc-$CARD"; fi
mkdir -p "$OUT" || { echo "cannot create $OUT; set QVUNEX_OUT"; exit 1; }
export QVUNEX_OUT="$OUT"
RAW=https://raw.githubusercontent.com/qaisermehdi3-coder/qvunex/main

if [ "${DC_INNER:-}" != "1" ]; then
  curl -sL "$RAW/run_dc.sh" -o "$OUT/run_dc.sh"
  DC_INNER=1 nohup bash "$OUT/run_dc.sh" "$@" > "$OUT/run.out" 2>&1 &
  echo "started in background, pid $!  (report: $OUT/report.txt)"
  sleep 3
  exec tail -n +1 -F "$OUT/report.txt" 2>/dev/null
fi

REP=$OUT/report.txt
: > "$REP"
say() { echo "$*" | tee -a "$REP"; }
now() { date +%s; }
mkdir -p "$OUT/facts" "$OUT/logs"
if [ -z "${HF_HOME:-}" ]; then
  if [ -d /workspace ] && [ -w /workspace ]; then export HF_HOME=/workspace/hf; else export HF_HOME="$OUT/hf"; fi
fi
mkdir -p "$HF_HOME" || { echo "cannot create $HF_HOME"; exit 1; }
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

# sweep.py: from the repo, or a local copy (QVUNEX_SWEEP_SRC, for testing only)
if [ -n "${QVUNEX_SWEEP_SRC:-}" ]; then cp "$QVUNEX_SWEEP_SRC" "$OUT/sweep.py"
else curl -sL "$RAW/benchmarks/sweep.py" -o "$OUT/sweep.py"; fi
SWEEP_MD5=$(md5sum "$OUT/sweep.py" | cut -c1-8)
# Add one thing to this copy of sweep.py: save each child's full vLLM log when
# QVUNEX_SWEEP_LOGDIR is set (KV cache size, the dtype vLLM chose). It does not
# touch what is measured. If the expected line is not found, nothing is changed.
PATCHMSG=$(python3 - "$OUT/sweep.py" <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
anchor = "            payload = None\n            for line in proc.stdout.splitlines():"
block = """            logdir = os.environ.get("QVUNEX_SWEEP_LOGDIR")
            if logdir:
                try:
                    os.makedirs(logdir, exist_ok=True)
                    name = "r%d-%s-%s-%s-b%d.log" % (
                        rep, model.replace("/", "_"), quant or args.dtype,
                        "eager" if eager else "graphs", batch)
                    with open(os.path.join(logdir, name), "w") as lf:
                        lf.write("# returncode %s\\n" % proc.returncode)
                        lf.write("# ---- stdout ----\\n" + (proc.stdout or ""))
                        lf.write("\\n# ---- stderr ----\\n" + (proc.stderr or ""))
                except OSError as e:
                    print("        (could not save the child log: %s)" % e, flush=True)

"""
if "QVUNEX_SWEEP_LOGDIR" in s:
    print("log patch: already present")
elif s.count(anchor) == 1:
    open(p, "w").write(s.replace(anchor, block + anchor)); print("log patch: applied")
else:
    print("log patch: NOT applied (anchor not found); vLLM logs will not be saved")
PY
)

say "QVUNEX - DATACENTER TIER SWEEP"
say "date_utc   $(date -u +%FT%TZ)"
say "card       $CARD (expects $NGPU x $WANT)"
say "price      \$$RATE per hour for this machine"
say "script     run_dc.sh md5 $(md5sum "${BASH_SOURCE[0]}" 2>/dev/null | cut -c1-8), sweep.py md5 $SWEEP_MD5 (repo copy; log patch applied at run time)"
say "logs       $PATCHMSG"
say "vllm       $(python3 -c 'import vllm; print(vllm.__version__)' 2>/dev/null)"
say "torch      $(python3 -c 'import torch; print(torch.__version__)' 2>/dev/null)"

# ---- facts for the conditions note ----
nvidia-smi --query-gpu=index,name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.mem,pci.bus_id --format=csv > "$OUT/facts/gpus.csv" 2>&1
nvidia-smi -q -d POWER,CLOCK > "$OUT/facts/power_clock.txt" 2>&1
nvidia-smi topo -m > "$OUT/facts/topo.txt" 2>&1
nvidia-smi nvlink -s > "$OUT/facts/nvlink.txt" 2>&1
lscpu > "$OUT/facts/lscpu.txt" 2>&1
{ echo "nproc $(nproc)"; free -g; echo; df -h "$HF_HOME" / 2>/dev/null; } > "$OUT/facts/host.txt" 2>&1
python3 -m pip list 2>/dev/null | grep -i -E "^(vllm|torch|transformers|flashinfer|triton|xformers) " > "$OUT/facts/versions.txt"

GPUN=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
GPUC=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -c .)
CPU=$(sed -n 's/^Model name: *//p' "$OUT/facts/lscpu.txt" | head -1)
say "gpu        $GPUN x $GPUC"
say "cpu        $CPU, nproc $(nproc)"
say "power/clk  $(sed -n 2p "$OUT/facts/gpus.csv")"
if [ "$NGPU" = 4 ]; then
  if grep -q "NV[0-9]" "$OUT/facts/topo.txt"; then IC="NVLink (topo shows NV links)"; else IC="PCIe (no NV links in topo)"; fi
  say "interconn  $IC - full matrix in facts/topo.txt"
fi
say "disk free  $(df -h "$HF_HOME" 2>/dev/null | awk 'NR==2{print $4}') at $HF_HOME"
say ""

STOP=""
case "$GPUN" in *"$WANT"*) ;; *) STOP="GPU is '$GPUN', expected $WANT" ;; esac
[ "$GPUC" -ge "$NGPU" ] || STOP="$GPUC GPU(s) visible, this card needs $NGPU"
if [ -n "$STOP" ]; then
  say "WRONG MACHINE: $STOP. Nothing was run. DESTROY this instance and rent the right one."
  exit 1
fi

MODELS="Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct"
DO72=0
if [ "$NGPU" = 4 ]; then
  FREEGB=$(df -BG "$HF_HOME" 2>/dev/null | awk 'NR==2{gsub("G","",$4); print $4}')
  if [ "${FREEGB:-0}" -ge 200 ]; then DO72=1; MODELS="$MODELS Qwen/Qwen2.5-72B-Instruct"
  else say "72B SKIPPED: only ${FREEGB:-?} GB free, it needs about 200 GB. Rent with a bigger disk for the 72B."; fi
fi

# ---- download everything before any timing ----
t=$(now)
python3 - $MODELS <<'PY' >> "$OUT/run.out" 2>&1
import sys
from huggingface_hub import snapshot_download
for m in sys.argv[1:]:
    print("fetching", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
    print("  done", m, flush=True)
PY
say "download   $(( $(now) - t )) s for: $MODELS"
say ""

COMMON="--batches 1,8,32,128 --modes graphs --max-model-len 1024 --repeats 3 --host-cpu ${CPU// /_} --host-vcpus $(nproc) --host-provider vast.ai_${CARD}"

run_one() {  # $1 model  $2 tag  $3 tp  $4 visible gpus
  local m=$1 tag=$2 tp=$3 vis=$4 t0 ok
  say "== $tag ($m, tensor parallel $tp) started $(date -u +%T)"
  t0=$(now)
  if [ "$tp" = 1 ]; then
    CUDA_VISIBLE_DEVICES=$vis VLLM_ENABLE_V1_MULTIPROCESSING=0 QVUNEX_SWEEP_LOGDIR="$OUT/logs/$tag" \
      python3 "$OUT/sweep.py" --model "$m" --tensor-parallel-size 1 $COMMON --out "$OUT/$CARD-$tag.csv" > "$OUT/sweep-$tag.out" 2>&1
  else
    CUDA_VISIBLE_DEVICES=$vis QVUNEX_SWEEP_LOGDIR="$OUT/logs/$tag" \
      python3 "$OUT/sweep.py" --model "$m" --tensor-parallel-size "$tp" $COMMON --out "$OUT/$CARD-$tag.csv" > "$OUT/sweep-$tag.out" 2>&1
  fi
  ok=$(grep -c ",ok," "$OUT/$CARD-$tag.csv" 2>/dev/null)
  say "   $tag: ${ok:-0}/12 ok in $(( ($(now) - t0) / 60 )) min"
  python3 - "$OUT/$CARD-$tag.csv" <<'PY' | tee -a "$REP"
import csv, statistics, sys
try:
    rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["status"] == "ok"]
except OSError:
    rows = []
by = {}
for r in rows:
    by.setdefault(int(r["batch"]), []).append(float(r["seconds_per_inference"]))
for b in sorted(by):
    v = by[b]
    print("   batch %3d: median %.6f s per inference (%d repeats, spread %.1f%%)"
          % (b, statistics.median(v), len(v), 100 * (max(v) - min(v)) / min(v)))
fails = []
try:
    fails = [r for r in csv.DictReader(open(sys.argv[1])) if r["status"] != "ok"]
except OSError:
    pass
for r in fails[:3]:
    print("   FAILED batch %s: %s" % (r["batch"], r["error"][:160]))
PY
  grep -h -E "GPU KV cache size|Maximum concurrency|dtype=" "$OUT/logs/$tag"/*.log 2>/dev/null \
    | sed -E 's/^.*(GPU KV cache size: [0-9,]+ tokens|Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x).*$/\1/; s/^.*(dtype=[a-z0-9.]+).*$/\1/' \
    | sort | uniq -c | sed "s/^/   $tag log: /" | tee -a "$REP"
}

run_one Qwen/Qwen2.5-1.5B-Instruct 1p5b 1 0
run_one Qwen/Qwen2.5-7B-Instruct 7b 1 0
[ "$DO72" = 1 ] && run_one Qwen/Qwen2.5-72B-Instruct 72b-tp4 4 0,1,2,3

say ""
say "WHAT THIS DOES NOT TELL YOU"
say "  One machine per card, synthetic prompts, 128 output tokens, offline batches"
say "  (all requests start together), no streaming, no network in the path."
say "  The CSV column gpu_count is what nvidia-smi sees on the machine; the GPUs a"
say "  run used are in tensor_parallel_size (1.5B and 7B ran on GPU 0 only)."
say ""
TGZ="dc-$CARD-files.tgz"
if [ -d /vllm-workspace ]; then
  cp "$REP" "/vllm-workspace/report-dc-$CARD.txt"
  tar czf "/tmp/$TGZ" --warning=no-file-changed --exclude=hf -C "$OUT" . && mv "/tmp/$TGZ" "/vllm-workspace/$TGZ"
  say "Files: /vllm-workspace/report-dc-$CARD.txt and /vllm-workspace/$TGZ"
else
  tar czf "/tmp/$TGZ" --warning=no-file-changed --exclude=hf --exclude="$TGZ" -C "$OUT" . && mv "/tmp/$TGZ" "$OUT/$TGZ"
  say "Files: $REP and $OUT/$TGZ"
fi
say "ALL DONE. Download report-dc-$CARD.txt and $TGZ. On a rented GPU, DESTROY the instance."
