# INTEGRATION SPEC v2.0 — Two-agent workflow

## 1. Contract freeze (before implementation)

Hai owner duyệt `MASTER_SPEC.md`, đặc biệt `include/knn_api.hpp`, giới hạn GPU k<=32, quy tắc comparator, error policy và `GpuTimings`.

Commit base branch chứa `specs/*.md` + file `include/knn_api.hpp` đã cung cấp; CMake phải hỗ trợ `-DKNN_ENABLE_CUDA=OFF` cho test CPU-only (header có chính xác signatures trong MASTER). Mỗi agent checkout từ cùng base commit. Không để agent tự tạo header khác.

## 2. Branch ownership

- **A:** `feature/gpu-cuda`: `src/cuda_distances.cu`, `src/cuda_topk.cu`, `report/gpu_section.md`, CUDA slides.
- **B:** `feature/cpu-evaluation`: `src/cpu_knn.cpp`, `src/gpu_v1_wrapper.cpp`, `src/main.cpp`, `tests`, `bench`, `scripts`, `CMakeLists.txt`, `README.md`, CPU/eval report + slides.
- Shared contract changes require review của cả hai; no rewriting other branch's files.

## 3. Development without waiting for other branch

- A can create **local private debug harness** (not committed to final main) for direct calls to `gpu_compute_distances` and `knn_gpu_v2`.
- B can build and test V0 CPU-only, and implement V1 wrapper against declared symbols; temporarily use link-time **test-only stub** for GPU functions in B local dev (clearly marked). Do not ship fake GPU implementation or CSV values.
- Both document integration assumptions and unresolved symbols in PR.

## 4. Merge sequence

1. Merge B CPU baseline / CMake/header-aware scaffold; confirm CPU tests PASS.
2. Merge A CUDA source; compile clean on target NVIDIA GPU machine, resolve linking only without refactoring ownership.
3. Test A distances first; V1 wrapper next; V2 selection next; full suite after.
4. Release binary must contain real `.cu` functions; verify with actual CUDA device; no stub or conditional GPU fake fallback.
5. Run 3 benchmark sizes; archive raw CSV, plots, command line and device metadata; update report and slides.

## 5. Definition of Done

- D0: exact spec signatures, C++17/CUDA build reproducible.
- D1: V0 manual and edge tests pass.
- D2: GPU distance verifies with safe float tolerance.
- D3: V2 GPU top-k has valid IDs, ties, no duplicates, no OOB, no CPU selection.
- D4: `--mode cpu|gpu_v1|gpu_v2`, `--verify`, `--suite` work; result files are real.
- D5: README, timing methodology, limitations, report and demo reflect implemented code.

## 6. PR checklist

- [ ] No edits outside file ownership (or reviewed cross-owner approval)
- [ ] No changes to frozen contract (or approved diff)
- [ ] Exact commands executed, environment, PASS/FAIL/SKIP results attached
- [ ] GPU code tested on **real GPU** or transparently marked untested
- [ ] Runtime / numerical corner cases addressed
- [ ] CSV and charts are derived from actual measurements
- [ ] Can explain design choices without depending on AI's summary

## 7. Essential communication

When API compatibility issue occurs, send: `symbol + signature + expected/actual + repro command + minimal proposed contract diff`; do not tell agent to 'fix everything'. When correctness fails: `mode + N,D,k,seed + first mismatch + expected/actual + device`. When performance is worse: retain raw data and explain, do not change measurement baseline to improve headline.
