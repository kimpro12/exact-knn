#!/bin/bash
# Extra experiments that answer likely review questions. Run from the repo root on the GPU box
# after building ./build (KNN_ENABLE_CUDA=ON). Writes everything under $OUT_REVIEW
# (default bench/review/). FAISS is optional: the step is skipped if `import faiss` fails.
#   1. FAISS IndexFlatL2 CPU/GPU as external yardsticks          -> faiss.csv
#   2. N sweep (1k..3M, D=128) for the spec suite (crossover)      -> scaling.csv
#   3. N sweep for the resident scenario (Q=1, Q=100)              -> scaling_resident.csv
#   4. Seed stability of the spec workloads (seeds 1, 2, 3)        -> seed{1,2,3}.csv
#   5. Nsight kernel times for the resident kernels (efficiency)   -> nsys_resident_*.csv
#   6. Exactness at N=1M on grid data (bit-identical distances)    -> exact_grid_1m.txt
#   7. GPU clocks/temperature before and after                     -> gpu_state.txt
set -u
B=./build/knn_bench
OUT=${OUT_REVIEW:-bench/review}
mkdir -p "$OUT"
gpu_state() { nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,clocks.max.sm,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv >> "$OUT/gpu_state.txt"; }

echo "# GPU state before" > "$OUT/gpu_state.txt"; gpu_state

if python3 -c "import faiss" 2>/dev/null; then
  python3 bench/faiss_compare.py "$OUT/faiss.csv" 5 1,10,100,1000 > "$OUT/faiss_log.txt" 2>&1
else
  echo "faiss not importable: FAISS comparison skipped (pip install faiss-gpu-cu12)" > "$OUT/faiss_log.txt"
fi

W=1000:128:10,3000:128:10,10000:128:10,30000:128:10,100000:128:10,300000:128:10,1000000:128:10,3000000:128:10
$B --suite --repeat 10 --warmup 2 --workloads $W --output "$OUT/scaling.csv" > "$OUT/scaling_log.txt" 2>&1
$B --suite-resident --repeat 5 --warmup 1 --queries 1,100 --loop-max-q 1 --workloads $W \
   --output "$OUT/scaling_resident.csv" > "$OUT/scaling_resident_log.txt" 2>&1

for s in 1 2 3; do
  $B --suite --repeat 10 --warmup 2 --seed $s --output "$OUT/seed$s.csv" > "$OUT/seed${s}_log.txt" 2>&1
done

for cfg in "1 2" "100 3" "100 1"; do
  command -v nsys > /dev/null || { echo "nsys not found: kernel timing step skipped" > "$OUT/nsys_skipped.txt"; break; }
  set -- $cfg
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o "$OUT/nsys_res_q$1_k$2" \
    $B --mode gpu_resident --N 1000000 --D 128 --k 10 --batch $1 --kernel $2 --warmup 1 --show 0 > /dev/null 2>&1
  nsys stats --report cuda_gpu_kern_sum --format csv --force-export=true -o "$OUT/nsys_resident_q$1_k$2" \
    "$OUT/nsys_res_q$1_k$2.nsys-rep" > /dev/null 2>&1
done
rm -f "$OUT"/*.sqlite

{
  echo "# N=1M D=128 k=32, grid data (exact float distances): every mode must print identical ids AND distances"
  for m in cpu cpu_mt gpu_v1 gpu_v1_opt gpu_v2 gpu_v2_opt; do
    $B --mode $m --N 1000000 --D 128 --k 32 --data grid --show 32 --warmup 0 | awk -v m=$m '/^ +[0-9]+ +[0-9]+ /{print m, $2, $3}'
  done
  $B --mode gpu_resident --N 1000000 --D 128 --k 32 --data grid --batch 1 --show 32 --warmup 0 | awk '/^ +[0-9]+ +[0-9]+ /{print "gpu_resident", $2, $3}'
} > "$OUT/exact_grid_1m.txt"

echo "# GPU state after" >> "$OUT/gpu_state.txt"; gpu_state
echo done > "$OUT/DONE"
