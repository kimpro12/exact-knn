# CPU + EVALUATION SPEC v2.0 — Người B / Independent evaluator

> Đọc `MASTER_SPEC.md` trước. Đây là **spec triển khai** cho Claude Code của người B. B không viết/sửa CUDA kernels. B xây dựng CPU oracle, hệ thống kiểm thử độc lập, benchmark, CLI, tài liệu thực nghiệm.

## A. File ownership và API

**B sở hữu:** `src/cpu_knn.cpp`, `src/gpu_v1_wrapper.cpp`, `src/main.cpp`, `tests/test_correctness.cpp`, `bench/benchmark.cpp`, `scripts/plot.py`, `CMakeLists.txt`, `README.md`, `report/cpu_eval_section.md` và slide liên quan.

**Exports B phải implement:**

- `knn::select_topk_cpu(const std::vector<float>& distances,int k)`.
- `knn::knn_cpu(const std::vector<float>& X,const std::vector<float>& q,int N,int D,int k)`.
- `knn::knn_gpu_v1(const std::vector<float>& X,const std::vector<float>& q,int N,int D,int k,knn::GpuTimings*)`.

V1 wrapper chỉ gọi `knn::gpu_compute_distances()` của A rồi `select_topk_cpu()`; **không viết `.cu`**. `src/main.cpp` và benchmark gọi public API; không phụ thuộc vào private CUDA symbols.

## B. Task B1 — CPU exact kNN (V0)

- Validate dimensions, k, finite floats; size N*D overflow-safe. V0 supports `1<=k<=N`.
- Tính Euclidean squared distance bằng vòng for float32, row-major; ID gốc i.
- `select_topk_cpu` tạo vector `(distances[i],i)`, strict comparator `(distance2,id)`; `nth_element` **chỉ khi k<N**; `sort` k phần tử; `k=N` sort toàn bộ.
- Test manual fixture `X=[[0,0],[1,1],[4,4],[2,0],[0,3]]`, q `[0,1]`, k=2 -> `(ID 0,1),dist2=1`.
- Test all zeros => IDs tăng; duplicates; `N=20,k=N`; invalid k, dimensions.
- Không dùng output GPU làm CPU expected.

## C. Task B2 — V1 orchestration

- Validate GPU supported k<=32; gọi A's `gpu_compute_distances(X,q,N,D,timings)` lấy vector length N.
- Call `select_topk_cpu(distances,k)`; output sorted k Neighbor.
- CPU selection time có thể đo trong benchmark bằng wrapper phụ hoặc profiling explicit, nhưng không sửa API hay tính CPU top-k vào `GpuTimings.topk_ms`.
- V1 phải compile/link khi A's file `.cu` đã merge; khi chạy standalone, sử dụng GPU mock **chỉ cho tests/dev target**. Không mock real benchmark.

## D. Task B3 — Independent correctness tests

**Implement `tests/test_correctness.cpp`:** fixtures expected tự tính hoặc hardcoded; compare CPU reference với V1/V2 mà không phụ thuộc vào code nội bộ GPU.

Mandatory test table:

| ID | Input | Expected |
|---|---|---|
| T01 | N5 D2 k2 manual | IDs 0,1; dist2 1,1 |
| T02 | N1 D1 k1 | exactly 1 neighbor |
| T03 | N20 D4 k20 | all IDs, sorted |
| T04 | N10000 D32 k1 | global min |
| T05 | equal distances | smallest ID first |
| T06 | duplicates differing ID | both candidates retained |
| T07 | all zeros | IDs 0..k-1 |
| T08 | N257 D8 k10 | last CUDA block safe |
| T09 | N1003 D16 k10 | partial block safe |
| T10 | random seed42 N10k/100k | comparisons within numeric policy |
| T11 | k5/10/16 | length, sorted, ID uniqueness |
| T12 | invalid k=0/k>N; GPU k>32 | clear exception |
| T13 | wrong X/q shape; NaN/Inf | clear exception |

- Stable integer-distance fixtures: exact IDs and tie order; distances abs/rel tolerance as MASTER.
- Random floats: compare distance and exact IDs **only if ordering stable**; report floating-point ambiguity rather than false failing. Can generate integer-coordinate random data to make deterministic top-k validation.
- GPU tests call real device; if no GPU, tests **SKIP with visible reason** (not PASS). CPU tests always run.
- A failing test prints mode, seed, N,D,k, expected vs actual neighbor (at least first mismatch), CUDA device info when applicable.

## E. Task B4 — Benchmark harness

- CLI command `./knn_bench --suite --repeat 20 --output bench/results.csv` generates **exact same X,q for three modes** per dataset and seed; warm-up prior to timed repetitions.
- Workloads exactly 10k×32, 100k×64, 1M×128; k10; optional vary k 1/5/10/16.
- Use `std::chrono::steady_clock` around **entire API call and returned CPU results** to get end-to-end. Include host GPU allocations/copies/synchronization; V1 includes CPU Top-k.
- A supplies `GpuTimings` via GPU public API. Report them separately as approximate component timings, **not as end-to-end**.
- Run >=10 repeats (default20), warm-up (e.g. 3), CSV each iteration; calculate median across runs and speedup median CPU / median V2.
- Do not time test data generation in program timings. Cache results only for preventing optimizations if needed but do not run CPU oracle inside timed window.
- GPU absent -> error for GPU benchmark or mark explicit `SKIP` with no fabricated ms. **Never write synthetic results.csv as real measurements.**
- Capture CPU model, GPU model, memory, OS, compiler, CUDA toolkit/driver versions and driver info if available. If runtime can't detect, record "unknown".
- CSV canonical columns: `mode,N,D,k,seed,repeat,run_index,end_to_end_ms,h2d_ms,distance_ms,topk_ms,d2h_ms,verified,gpu_name,notes`.

## F. Task B5 — Plot/analysis

`plot.py` reads actual CSV, validates required columns, aggregates by median; produces `bench/fig_latency.png`, `bench/fig_speedup.png` and optionally breakdown. Labels: "End-to-end latency (ms)" and "Speedup V2 vs CPU"; no misleading GPU compute-only comparison.

Analysis points: N nhỏ GPU chậm do kernel launch/copy; V1 D2H N distances overhead; V2 k reduction serial rounds per block; n lớn GPU may accelerate; bottleneck distance vs selection vs transfers. Nếu V2 slower, ghi đúng và giải thích.

## G. Task B6 — Project assembly, CLI and docs

- `CMakeLists.txt` with C++17 and tùy chọn `KNN_ENABLE_CUDA=ON/OFF` (CPU-only configure phải chạy được kể cả không có CUDA toolkit); CUDA enabled khi ON; compiler/toolkit setup documented; no hardcode particular CUDA arch if possible. Build targets CPU tests and combined executable with A's `.cu` linked after merge.
- `src/main.cpp` accepts `--mode cpu|gpu_v1|gpu_v2`, `--N`, `--D`, `--k`, `--seed`; `--verify`; `--suite`, `--repeat`, `--output`. `--mode` prints top-k neighbors, elapsed. `--verify` runs real suite; avoid duplicate testing logic between executable/CTest.
- README: prerequisites, cmake build commands, run examples, verify and benchmark instructions, output formats, table of limitations and fair timing methodology.
- Report section: problem/CPU baseline, test matrix with observed outputs, benchmark environment, median latency and speedup table, charts, limitations and citations. Slide: kNN problem/example/CPU V0, correctness, plots, quantitative discussion.

## H. Acceptance / milestones

1. B1 CPU baseline + 3 manual fixtures pass without GPU.
2. B2 V1 wrapper compiles against frozen header; GPU integration pending A's symbols.
3. B3 tests implemented and demonstrably detect intentionally wrong outputs (e.g. wrong order / duplicate ID); report skip truthfully without GPU.
4. B4/5 benchmark harness outputs canonical CSV and plots from **real** measurements; show configurations/median methods.
5. B6 clean integrated build against A's sources; `--mode cpu`, `gpu_v1`, `gpu_v2`, `--verify`, `--suite` run correctly on real GPU.
6. Handoff PR includes test results, benchmark raw CSV, plot, README, report section; B can defend validity of CPU oracle and speedup calculation.

## I. Cấm agent làm lệch trách nhiệm

- Không ghi đè `src/cuda_distances.cu`, `src/cuda_topk.cu`, các NVIDIA timing internals.
- Không viết V2 Top-k bằng CPU, không dựng GPU results bằng mock, không hardcode output PASS.
- Không làm CPU baseline intentionally slow để tăng speedup; không dùng input khác nhau giữa 3 modes.
- Không sửa `include/knn_api.hpp` sau frozen contract mà không có sự đồng ý của A.
- Không biến báo cáo thành lời khẳng định "WarpSelect implemented" hoặc "GPU guaranteed faster".
