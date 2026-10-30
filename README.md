# GPU Exact kNN (CUDA): V0 CPU, V1 GPU + CPU, V2 full GPU

Repo này tìm **k láng giềng gần nhất, chính xác (exact)** cho **một truy vấn** trên N vector float32 D chiều, dùng bình phương khoảng cách Euclid. Có ba phiên bản theo `specs/MASTER_SPEC.md`:

| Bản | Tính khoảng cách | Chọn Top-k | Dữ liệu GPU → CPU |
|---|---|---|---|
| **V0** `knn_cpu` | CPU (1 luồng) | CPU `nth_element` + `sort` | — |
| **V1** `knn_gpu_v1` | GPU, mỗi thread 1 vector | CPU `select_topk_cpu` | **N** distances |
| **V2** `knn_gpu_v2` | GPU, mỗi thread 1 vector | GPU, Top-k theo block, nhiều tầng | chỉ **k** `Neighbor` |

Public API nằm trong `include/knn_api.hpp`. File này đã freeze và được giữ nguyên đúng như spec.

## Build

Cần CMake ≥ 3.18 và trình biên dịch C++17. Bản GPU cần thêm CUDA Toolkit (đã test với CUDA 13.2). Nếu dùng CMake ≥ 3.24, kiến trúc GPU tự nhận theo card đang có (`native`). Có thể chỉ định thủ công, ví dụ `-DCMAKE_CUDA_ARCHITECTURES=86`.

```bash
cmake -S . -B build -DKNN_ENABLE_CUDA=ON
```

```bash
cmake --build build -j
```

Bản chỉ có CPU (không cần CUDA toolkit):

```bash
cmake -S . -B build-cpu -DKNN_ENABLE_CUDA=OFF && cmake --build build-cpu -j
```

Ở bản này, các hàm GPU **throw `std::runtime_error`**, không bao giờ trả kết quả giả. Test GPU sẽ báo `SKIP` kèm lý do.

## Chạy

```bash
./build/knn_bench --mode cpu    --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v1 --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v2 --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --verify --seed 42
./build/knn_bench --suite --repeat 20 --output bench/results.csv      # thêm --vary-k cho k=1/5/10/16
python3 scripts/plot.py bench/results.csv bench                      # cần matplotlib + pandas
ctest --test-dir build --output-on-failure
```

- `--mode` in ra top-k gồm rank, id, dist2, thời gian end-to-end, và thời gian từng thành phần GPU (CUDA events). Mặc định có 1 lần warm-up không tính giờ (`--warmup 0` để tắt). `--data grid` sinh dữ liệu lưới để có khoảng cách chính xác.
- `--verify` chạy bộ test độc lập trong `tests/test_correctness.cpp`. CTest dùng chung bộ test này.
- `--suite` ghi CSV chuẩn, mỗi lần chạy có tính giờ là một dòng, và ghi thêm `system_info.txt`.

## Tính đúng (correctness)

Kết quả chạy thật trên **NVIDIA GeForce RTX 3060** (`bench/verify_gpu.txt`): **130 PASS, 0 FAIL, 0 SKIP**. Bản CPU-only cho 43 PASS và 87 SKIP.

Nguồn giá trị kỳ vọng (expected) trong test:
- fixture tính tay, ví dụ T01 5 điểm và T03 với N=k=20;
- dữ liệu dựng theo quy tắc, gồm các trường hợp hòa khoảng cách, trùng vector và toàn số 0;
- oracle brute-force độc lập, sort toàn bộ, không đi qua `nth_element`.

**Không dùng output của GPU làm expected.** Dữ liệu `grid` có tọa độ thuộc {-1,-0.5,0,0.5,1}, nên mọi khoảng cách đều tính chính xác trong float32. Nhờ vậy có thể so khớp chính xác ID, thứ tự và cách phá hòa (tie-break) qua nhiều tầng của V2, kể cả với k=32 và N=65537.

Với dữ liệu float ngẫu nhiên, test áp dụng chính sách sai số `|Δ| ≤ 1e-4 + 1e-4·|ref|` cho khoảng cách. ID chỉ được so chính xác ở những rank mà khoảng cách cách xa các rank lân cận hơn biên sai số. Ngoài ra, test tính lại khoảng cách thật của từng ID trả về (bằng double). T00 kiểm tra rằng bộ checker thực sự bắt được các kết quả sai cố ý: sai thứ tự, trùng ID, sai ID, sai khoảng cách, thiếu phần tử, ID ngoài miền.

`compute-sanitizer` (memcheck, racecheck, synccheck, initcheck) trên V1 và V2 với N=20/257/1003/70000, k tới 32: **0 lỗi**.

## Benchmark (số đo thật)

Máy đo: RTX 3060 12 GB (CC 8.6), driver 595.99.02, CUDA 13.2, AMD Ryzen 5 5600X, Ubuntu 24.04, g++ 13.3, bản Release. Cấu hình chạy: 3 lần warm-up, 20 lần lặp, lấy **median**, seed 42, cả 3 mode dùng cùng X và q. Dữ liệu thô nằm ở `bench/results.csv`, log ở `bench/suite_log.txt`.

| Workload | V0 CPU | V1 | V2 | Speedup V2 = CPU/V2 | V2: H2D / dist / top-k / D2H (ms) |
|---|---:|---:|---:|---:|---|
| N=10k, D=32, k=10 | 0.138 ms | 0.730 ms | 0.708 ms | **0.19×** | 0.502 / 0.014 / 0.021 / 0.011 |
| N=100k, D=64, k=10 | 3.47 ms | 10.64 ms | 10.06 ms | **0.35×** | 9.02 / 0.130 / 0.042 / 0.012 |
| N=1M, D=128, k=10 | 85.6 ms | 211.7 ms | 201.3 ms | **0.43×** | 179.2 / 3.03 / 0.292 / 0.015 |

Quét k với N=100k, D=128: V2 top-k mất 0.013 / 0.025 / 0.043 / 0.070 ms cho k = 1 / 5 / 10 / 16, tăng gần tuyến tính theo k. Thời gian end-to-end gần như không đổi (khoảng 20.4 ms), vì H2D chiếm phần lớn.

![latency](bench/fig_latency.png)
![speedup](bench/fig_speedup.png)
![breakdown](bench/fig_breakdown_v2.png)

**Kết luận trung thực:** trên máy này, GPU **chậm hơn** CPU khi tính end-to-end ở cả 3 workload. Nguyên nhân là mỗi lần gọi API, toàn bộ X phải được copy lên GPU, chiếm 71–90% thời gian của V2. Với X cỡ 512 MB, H2D chỉ đạt khoảng 2.9 GB/s, vì là pageable memory và GPU của instance này chạy link **PCIe x4** (`nvidia-smi` báo width hiện tại x4, tối đa x16). Phần tính toán trên GPU thì nhanh: kernel distance cho 1M×128 mất 3.03 ms. V2 nhanh hơn V1 ở mọi workload: chọn top-k trên GPU mất 0.29 ms, trong khi top-k trên CPU mất 8.9 ms, và V2 chỉ cần D2H k kết quả thay vì 4 MB distances. Xem phân tích đầy đủ trong `report/`.

## Phương pháp đo (công bằng)

- **End-to-end** = `std::chrono::steady_clock` đo từ ngay trước lời gọi API đến khi vector kết quả đã về CPU. Bao gồm validate input, cấp phát, H2D, kernel, D2H, đồng bộ và Top-k CPU (với V1). **Không** tính thời gian sinh dữ liệu và không chạy oracle trong cửa sổ đo.
- `h2d/distance/topk/d2h_ms` là **component timing** đo bằng CUDA events trên cùng một stream. Không được cộng chúng lại để gọi là end-to-end.
- Dòng `v1_cpu_topk_component` trong CSV đo riêng `select_topk_cpu` (phần CPU của V1). Đây chỉ là một thành phần, không phải end-to-end.
- Mỗi lần chạy có tính giờ đều được kiểm tra lại so với kết quả V0 (cột `verified`).
- Speedup = median(T_CPU) / median(T_mode).

## Giới hạn

| Giới hạn | Ghi chú |
|---|---|
| GPU chỉ hỗ trợ 1 ≤ k ≤ min(N, 32) | k=33 bị từ chối bằng `std::invalid_argument`. V0 nhận mọi k từ 1 đến N. |
| Một query mỗi lần gọi, X copy lại mỗi lần | API nhận `std::vector` trên host nên H2D chiếm phần lớn thời gian. Dùng pinned memory, giữ X thường trú trên GPU hoặc batch nhiều query sẽ cải thiện, nhưng nằm ngoài contract. |
| V0 chạy 1 luồng | Đây là baseline tuần tự đúng như đề, không cố tình làm chậm, build `-O3`. CPU đa luồng sẽ còn nhanh hơn. |
| CPU và GPU không giống nhau đến từng bit | nvcc có thể gộp phép nhân-cộng thành FMA. Sai số đo được nhỏ hơn hoặc bằng 6.2e-6 trên dữ liệu [-1,1], được xử lý bằng chính sách tolerance. |
| Chỉ nhận giá trị hữu hạn | NaN/Inf bị từ chối. Test và benchmark dùng giá trị trong [-1,1]. |
| Không dùng WarpSelect/Thrust/CUB/FAISS | Top-k là k vòng argmin song song theo block (dùng warp shuffle và shared memory). |

## Cấu trúc

```
include/knn_api.hpp        public API (frozen)
src/cpu_knn.cpp            V0 + select_topk_cpu
src/gpu_v1_wrapper.cpp     V1 = gpu_compute_distances + select_topk_cpu
src/cuda_distances.cu      distance kernel, gpu_compute_distances, thông tin GPU
src/cuda_topk.cu           V2: Top-k phân tầng trên GPU
src/gpu_unavailable.cpp    chỉ dùng cho bản -DKNN_ENABLE_CUDA=OFF (hàm GPU throw)
src/knn_validate.hpp, src/cuda_common.cuh, src/datagen.hpp, src/gpu_info.hpp   helper nội bộ
src/main.cpp               CLI knn_bench
tests/                     bộ test độc lập (+ checker dùng chung cho benchmark)
bench/                     harness benchmark + kết quả thật (CSV, log, hình)
scripts/plot.py            vẽ biểu đồ từ CSV thật
report/                    phần báo cáo GPU và CPU/evaluation
specs/                     spec gốc
```
