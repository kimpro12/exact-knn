#!/bin/bash
# One-command reproduction of every result in this repository (see REPRODUCE.md).
# Usage (repo root, NVIDIA GPU machine):  bash scripts/reproduce_all.sh [OUT_DIR]
# Default OUT_DIR: bench/results/repro_<hostname>. Re-runs build, correctness, sanitizers, the
# spec benchmark, chunk sweep, Nsight timelines, the resident extension and the review
# experiments, then regenerates every table/figure for OUT_DIR. Took ~6 min on an
# RTX 3060 + Ryzen 5600X (PCIe 4.0 x16); needs ~4 GB free RAM and ~1 GB GPU memory.
set -euo pipefail
OUT=${1:-bench/results/repro_$(hostname)}
REPEAT=${REPEAT:-20}
B=./build/knn_bench
step() { printf '\n==== [%s] %s\n' "$(date +%H:%M:%S)" "$*"; }

step "build (Release, CUDA on)"
cmake -S . -B build -DKNN_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build build -j"$(nproc)" 2>&1 | grep -E "warning|error" || true
mkdir -p "$OUT/nsys" "$OUT/resident"

step "machine description"
$B --info > "$OUT/system_info.txt"
nvidia-smi --query-gpu=name,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,memory.total,driver_version --format=csv > "$OUT/nvidia_smi.txt"
cat "$OUT/system_info.txt" "$OUT/nvidia_smi.txt"
if grep -q ", 16, 16," "$OUT/nvidia_smi.txt"; then :; else
  echo "NOTE: GPU is not on a x16 link; transfer-bound results (V1/V2) will differ from the x16 numbers."
fi

step "correctness suite (must end with 0 FAIL)"
$B --verify > "$OUT/verify_gpu.txt" || { tail -5 "$OUT/verify_gpu.txt"; echo "verify FAILED"; exit 1; }
tail -1 "$OUT/verify_gpu.txt"

if command -v compute-sanitizer > /dev/null || [ -x /usr/local/cuda/bin/compute-sanitizer ]; then
  step "compute-sanitizer (memcheck/racecheck/synccheck/initcheck)"
  CS=$(command -v compute-sanitizer || echo /usr/local/cuda/bin/compute-sanitizer)
  {
    for mode in gpu_v1 gpu_v2 gpu_v1_opt gpu_v2_opt; do
      for tool in memcheck racecheck synccheck initcheck; do
        for cfg in "--N 20 --D 4 --k 20" "--N 257 --D 8 --k 10" "--N 1003 --D 16 --k 32" "--N 70000 --D 16 --k 16"; do
          o=$($CS --tool $tool --error-exitcode 9 $B --warmup 1 --show 0 --mode $mode $cfg 2>&1) && rc=0 || rc=$?
          echo "$mode $tool [$cfg] rc=$rc :: $(echo "$o" | grep -E "ERROR SUMMARY|RACECHECK SUMMARY" | tr -d =)"
        done
      done
    done
    for tool in memcheck racecheck synccheck initcheck; do
      for kern in 1 2 3; do
        for cfg in "--N 20 --D 4 --k 20 --batch 3" "--N 5000 --D 33 --k 32 --batch 70" "--N 100000 --D 16 --k 10 --batch 9"; do
          o=$($CS --tool $tool --error-exitcode 9 $B --mode gpu_resident --kernel $kern --warmup 0 --show 0 $cfg 2>&1) && rc=0 || rc=$?
          echo "gpu_resident $tool kernel=$kern [$cfg] rc=$rc :: $(echo "$o" | grep -E "ERROR SUMMARY|RACECHECK SUMMARY" | tr -d =)"
        done
      done
    done
  } > "$OUT/sanitizer.txt"
  echo "clean runs: $(grep -c 'rc=0' "$OUT/sanitizer.txt"), non-clean: $(grep -vc 'rc=0' "$OUT/sanitizer.txt")"
fi

step "spec benchmark: 3 workloads + k sweep, all modes (repeat $REPEAT)"
$B --suite --repeat "$REPEAT" --warmup 3 --vary-k --output "$OUT/results.csv" > "$OUT/suite_log.txt"
grep speedup "$OUT/suite_log.txt"

step "V2-opt staging chunk sweep"
{
  echo "# V2-opt chunk-size sweep, N=1M D=128 k=10, 3 runs each (warmup 2)"
  for cb in 1048576 4194304 16777216 67108864; do
    printf "chunk_bytes=%-9s " $cb
    for i in 1 2 3; do
      $B --mode gpu_v2_opt --N 1000000 --D 128 --k 10 --warmup 2 --show 0 --chunk-bytes $cb | grep -o "end_to_end_ms=[0-9.]*" | tr "\n" " "
    done
    echo
  done
} > "$OUT/chunk_sweep_v2_opt.txt"
cat "$OUT/chunk_sweep_v2_opt.txt"

if command -v nsys > /dev/null; then
  step "Nsight Systems timelines (one call each, N=1M)"
  for m in gpu_v1 gpu_v2 gpu_v1_opt gpu_v2_opt; do
    nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "$OUT/nsys/$m" \
      $B --mode $m --N 1000000 --D 128 --k 10 --warmup 1 --show 0 > /dev/null 2>&1
    nsys export --type=sqlite --force-overwrite=true -o "$OUT/nsys/$m.sqlite" "$OUT/nsys/$m.nsys-rep" > /dev/null 2>&1
    python3 scripts/nsys_timeline.py extract "$OUT/nsys/$m.sqlite" "$OUT/nsys/timeline_$m.csv"
    rm -f "$OUT/nsys/$m.sqlite"
  done
fi

step "resident/batched extension (Q = 1, 10, 100, 1000)"
$B --suite-resident --repeat 5 --warmup 1 --queries 1,10,100,1000 --output "$OUT/resident/results_resident.csv" \
  > "$OUT/resident/resident_log.txt"
grep speedup "$OUT/resident/resident_log.txt"

step "review experiments (FAISS, N sweep, seeds, kernel efficiency, 1M exactness)"
OUT_REVIEW="$OUT/review" bash scripts/run_review_experiments.sh

step "tables and figures"
if python3 -c "import matplotlib, pandas" 2>/dev/null; then
  python3 scripts/plot.py "$OUT/results.csv" "$OUT" > /dev/null
  python3 scripts/resident_report.py "$OUT/resident/results_resident.csv" "$OUT/resident"
  if ls "$OUT"/nsys/timeline_*.csv > /dev/null 2>&1; then
    python3 scripts/nsys_timeline.py plot "$OUT/nsys/fig_timeline.png" "V1=$OUT/nsys/timeline_gpu_v1.csv" \
      "V2=$OUT/nsys/timeline_gpu_v2.csv" "V1-opt (ext.)=$OUT/nsys/timeline_gpu_v1_opt.csv" \
      "V2-opt (ext.)=$OUT/nsys/timeline_gpu_v2_opt.csv"
  fi
  python3 scripts/review_report.py "$OUT"
  python3 scripts/make_table.py bench/results > bench/results/comparison.md
else
  echo "matplotlib/pandas missing: raw CSVs are in $OUT; run the scripts/*.py reports on a machine that has them"
fi
step "done -> $OUT"
