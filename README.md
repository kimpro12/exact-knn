# GPU Exact kNN (CUDA): V0 CPU, V1 GPU + CPU, V2 full GPU

Repo này tìm **k láng giềng gần nhất, chính xác (exact)** cho **một truy vấn** trên N vector float32 D chiều, dùng bình phương khoảng cách Euclid. Có ba phiên bản theo `specs/MASTER_SPEC.md`, cộng thêm hai bản mở rộng tối ưu:

| Bản | Tính khoảng cách | Chọn Top-k | Dữ liệu GPU → CPU |
|---|---|---|---|
| **V0** `knn_cpu` | CPU (1 luồng) | CPU `nth_element` + `sort` | — |
| **V1** `knn_gpu_v1` | GPU, mỗi thread 1 vector | CPU `select_topk_cpu` | **N** distances |
| **V2** `knn_gpu_v2` | GPU, mỗi thread 1 vector | GPU, Top-k theo block, nhiều tầng | chỉ **k** `Neighbor` |
| *V1-opt* `knn::opt::knn_gpu_v1_opt` | giống V1 | giống V1 (CPU) | **N** distances |
| *V2-opt* `knn::opt::knn_gpu_v2_opt` | giống V2 | giống V2 | chỉ **k** `Neighbor` |

Public API nằm trong `include/knn_api.hpp`. File này đã freeze và được giữ nguyên đúng như spec.

**V1-opt và V2-opt là phần mở rộng ngoài spec.** Hai hàm này khai báo trong header nội bộ `src/knn_gpu_opt.hpp`, không nằm trong contract đã freeze, và được báo cáo tách riêng khỏi V0/V1/V2. Đầu vào, cách validate, giới hạn k và kết quả giống hệt V1/V2 tương ứng; kernel tính khoảng cách và kernel Top-k cũng dùng chung. V1-opt vẫn copy N distances về và chọn top-k trên CPU, V2-opt vẫn chọn top-k trên GPU. Chỉ có phía host và phần truyền dữ liệu thay đổi:
1. Copy X lên GPU theo từng chunk 4 MiB qua 2 pinned buffer, trên 2 stream. Nhờ vậy H2D của chunk sau chạy chồng lên kernel distance của chunk trước.
2. Bước kiểm tra NaN/Inf của X được gộp vào lúc copy sang pinned buffer, nên X chỉ cần đọc một lần.
3. Bộ nhớ device, pinned buffer, stream và event được cache lại giữa các lần gọi, nên khi chạy ổn định không còn `cudaMalloc`/`cudaFree` 512 MB mỗi lần.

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
./build/knn_bench --mode cpu        --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v1     --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v2     --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v1_opt --N 100000 --D 64 --k 10 --seed 42   # mở rộng
./build/knn_bench --mode gpu_v2_opt --N 100000 --D 64 --k 10 --seed 42   # mở rộng; --chunk-bytes N để thử kích thước chunk
./build/knn_bench --verify --seed 42
./build/knn_bench --suite --repeat 20 --output bench/results.csv          # thêm --vary-k cho k=1/5/10/16
python3 scripts/plot.py bench/results.csv bench                          # cần matplotlib + pandas
python3 scripts/make_table.py bench/results > bench/results/comparison.md # bảng so sánh từ mọi máy
ctest --test-dir build --output-on-failure
```

- `--mode` in ra top-k gồm rank, id, dist2, thời gian end-to-end, và thời gian từng thành phần GPU (CUDA events). Mặc định có 1 lần warm-up không tính giờ (`--warmup 0` để tắt). `--data grid` sinh dữ liệu lưới để có khoảng cách chính xác.
- `--verify` chạy bộ test độc lập trong `tests/test_correctness.cpp`. CTest dùng chung bộ test này.
- `--suite` ghi CSV chuẩn, mỗi lần chạy có tính giờ là một dòng, và ghi thêm `system_info.txt`.

## Tính đúng (correctness)

Trên **RTX 3060**, `--verify` cho **232 PASS, 0 FAIL, 0 SKIP**, gồm cả V1-opt và V2-opt (`bench/results/pcie_x16/verify_gpu.txt`). Bản CPU-only cho 43 PASS và 189 SKIP.

Nguồn giá trị kỳ vọng (expected) trong test:
- fixture tính tay, ví dụ T01 5 điểm và T03 với N=k=20;
- dữ liệu dựng theo quy tắc, gồm các trường hợp hòa khoảng cách, trùng vector và toàn số 0;
- oracle brute-force độc lập, sort toàn bộ, không đi qua `nth_element`.

**Không dùng output của GPU làm expected.** Dữ liệu `grid` có tọa độ thuộc {-1,-0.5,0,0.5,1}, nên mọi khoảng cách đều tính chính xác trong float32. Nhờ vậy có thể so khớp chính xác ID, thứ tự và cách phá hòa (tie-break) qua nhiều tầng của V2, kể cả với k=32 và N=65537.

Với dữ liệu float ngẫu nhiên, test áp dụng chính sách sai số `|Δ| ≤ 1e-4 + 1e-4·|ref|` cho khoảng cách. ID chỉ được so chính xác ở những rank mà khoảng cách cách xa các rank lân cận hơn biên sai số. Ngoài ra, test tính lại khoảng cách thật của từng ID trả về (bằng double). T00 kiểm tra rằng bộ checker thực sự bắt được các kết quả sai cố ý: sai thứ tự, trùng ID, sai ID, sai khoảng cách, thiếu phần tử, ID ngoài miền.

T14 ép V1-opt và V2-opt dùng chunk rất nhỏ: 4 byte, 448 byte và 4 KiB, tức hàng nghìn chunk với số dòng lẻ. Test này cũng kiểm tra NaN nằm ở chunk cuối bị từ chối, và lần gọi kế tiếp vẫn chạy đúng.

`compute-sanitizer` (memcheck, racecheck, synccheck, initcheck) trên V1, V2, V1-opt và V2-opt: **0 lỗi**.

## Benchmark (số đo thật)

Cả hai máy đều là instance vast.ai với cùng cấu hình: RTX 3060 12 GB (CC 8.6), driver 595.99.02, CUDA 13.2, AMD Ryzen 5 5600X, Ubuntu 24.04, g++ 13.3, bản Release. **Chỉ khác nhau ở link PCIe** giữa CPU và GPU. Cấu hình chạy: 3 lần warm-up, 20 lần lặp, lấy **median**, seed 42, mọi mode dùng cùng X và q.

Bảng đầy đủ (cả hai máy, mọi workload, kèm breakdown từng thành phần) nằm ở **[`bench/results/comparison.md`](bench/results/comparison.md)**, được sinh tự động từ CSV.

### Máy PCIe x16 (`bench/results/pcie_x16/`)

| Workload | V0 CPU | V1 | V2 | *V1-opt* | *V2-opt* | Speedup V1 / **V2** | Speedup *V1-opt* / *V2-opt* |
|---|---:|---:|---:|---:|---:|---|---|
| N=10k, D=32, k=10 | 0.136 ms | 0.305 ms | 0.308 ms | 0.174 ms | 0.159 ms | 0.45× / **0.44×** | 0.78× / 0.86× |
| N=100k, D=64, k=10 | 3.48 ms | 2.62 ms | 2.38 ms | 1.99 ms | 1.53 ms | 1.33× / **1.46×** | 1.75× / 2.28× |
| N=1M, D=128, k=10 | 86.1 ms | 65.0 ms | 57.5 ms | 40.4 ms | 30.9 ms | 1.32× / **1.50×** | 2.13× / 2.79× |

Quét k với N=100k, D=128 và k = 1/5/10/16: V1 đạt 1.37–1.38×, V2 1.48–1.56×, V1-opt 2.07–2.16×, V2-opt 2.51–2.64×.

![latency x16](bench/results/pcie_x16/fig_latency.png)
![speedup x16](bench/results/pcie_x16/fig_speedup.png)
![breakdown x16](bench/results/pcie_x16/fig_breakdown_v2.png)

### Máy PCIe x4 (`bench/results/pcie_x4/`, chỉ có V0/V1/V2)

| Workload | V0 CPU | V1 | V2 | Speedup V2 |
|---|---:|---:|---:|---:|
| N=10k, D=32, k=10 | 0.138 ms | 0.730 ms | 0.708 ms | 0.19× |
| N=100k, D=64, k=10 | 3.47 ms | 10.64 ms | 10.06 ms | 0.35× |
| N=1M, D=128, k=10 | 85.6 ms | 211.7 ms | 201.3 ms | 0.43× |

### Diễn giải

- **Thứ quyết định kết quả là đường truyền PCIe, không phải GPU.** Cùng card, cùng CPU, nhưng H2D 512 MB mất 179 ms trên máy x4 (khoảng 2.9 GB/s) và chỉ 33.4 ms trên máy x16 (khoảng 15.4 GB/s, pageable). Nhờ vậy, ở workload 1M, V2 đổi từ chậm hơn CPU (0.43×) thành nhanh hơn CPU (1.50×).
- **Phần tính toán trên GPU gần như không đổi giữa hai máy:** kernel distance 1M×128 mất 3.0 ms, top-k mất 0.31 ms. Top-k trên CPU (phần CPU của V1) mất khoảng 9 ms, nên V2 luôn nhanh hơn V1, và V2-opt luôn nhanh hơn V1-opt. Riêng workload 10k thì V1 ≈ V2 (0.305 so với 0.308 ms), vì top-k trên 10k phần tử chỉ mất 0.02 ms.
- **Bản -opt lấy lại phần overhead của host.** Trên máy x16, khoảng 20 ms trong thời gian V2 ở workload 1M là overhead phía host: quét kiểm tra 512 MB, cấp phát và giải phóng 512 MB. Bản -opt gộp và chồng các bước này lại: pipeline H2D + distance chỉ mất khoảng 30.5–31 ms cho 512 MB. V1-opt (40.4 ms) chậm hơn V2-opt (30.9 ms) gần đúng bằng thời gian chọn top-k trên CPU (khoảng 9 ms). Chunk 4 MiB là tốt nhất trong các kích thước đã thử với V2-opt (1 MiB: 32.9 ms, 4 MiB: 30.4, 16 MiB: 36.5, 64 MiB: 49.9).
- **Workload 10k vẫn thua CPU ở mọi bản GPU**, kể cả V2-opt (0.86×). Với input chỉ 1.3 MB, chi phí cố định của mỗi lần gọi đã lớn hơn toàn bộ thời gian V0 (0.14 ms).

## Phương pháp đo (công bằng)

- **End-to-end** = `std::chrono::steady_clock` đo từ ngay trước lời gọi API đến khi vector kết quả đã về CPU. Bao gồm validate input, cấp phát, H2D, kernel, D2H, đồng bộ và Top-k CPU (với V1). **Không** tính thời gian sinh dữ liệu và không chạy oracle trong cửa sổ đo.
- `h2d/distance/topk/d2h_ms` là **component timing** đo bằng CUDA events trên cùng một stream. Không được cộng chúng lại để gọi là end-to-end. Riêng các bản -opt: `h2d_ms` là khoảng thời gian pipeline H2D + distance chạy chồng nhau, nên `distance_ms` = 0.
- Các bản -opt được đo ở trạng thái ổn định: bộ nhớ đã được cấp phát từ lần warm-up đầu tiên. Lần gọi đầu tiên sẽ chậm hơn vì phải cấp phát.
- Dòng `v1_cpu_topk_component` trong CSV đo riêng `select_topk_cpu` (phần CPU của V1). Đây chỉ là một thành phần, không phải end-to-end.
- Mỗi lần chạy có tính giờ đều được kiểm tra lại so với kết quả V0 (cột `verified`).
- Speedup = median(T_CPU) / median(T_mode).

## Giới hạn

| Giới hạn | Ghi chú |
|---|---|
| GPU chỉ hỗ trợ 1 ≤ k ≤ min(N, 32) | k=33 bị từ chối bằng `std::invalid_argument`. V0 nhận mọi k từ 1 đến N. |
| Một query mỗi lần gọi, X copy lại mỗi lần | Do API nhận `std::vector` trên host. Giữ X thường trú trên GPU hoặc batch nhiều query sẽ còn nhanh hơn nhiều, nhưng nằm ngoài contract. |
| Số đo chỉ đúng cho máy đã đo | Kết quả phụ thuộc mạnh vào PCIe: x4 thì GPU thua, x16 thì GPU thắng. |
| Bản -opt giữ bộ nhớ GPU và pinned memory giữa các lần gọi | Gọi `release_gpu_opt_resources()` để giải phóng. Có mutex nên an toàn khi gọi từ nhiều luồng, nhưng các lời gọi sẽ chạy tuần tự. |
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
src/cuda_topk.cu           V2: Top-k phân tầng trên GPU (dùng chung với V2-opt)
src/cuda_opt.cu            V1-opt / V2-opt (mở rộng): pipeline pinned + bộ nhớ cache
src/knn_gpu_opt.hpp        khai báo nội bộ của V1-opt / V2-opt
src/gpu_unavailable.cpp    chỉ dùng cho bản -DKNN_ENABLE_CUDA=OFF (hàm GPU throw)
src/knn_validate.hpp, src/cuda_common.cuh, src/datagen.hpp, src/gpu_info.hpp   helper nội bộ
src/main.cpp               CLI knn_bench
tests/                     bộ test độc lập (+ checker dùng chung cho benchmark)
bench/benchmark.*          harness benchmark
bench/results/pcie_x4/     số đo thật, máy PCIe x4 (CSV, log, verify, system info, hình)
bench/results/pcie_x16/    số đo thật, máy PCIe x16 (có V1-opt, V2-opt)
bench/results/comparison.md  bảng so sánh V0/V1/V2 sinh từ CSV
scripts/plot.py            vẽ biểu đồ từ CSV thật
scripts/make_table.py      sinh bảng so sánh từ CSV thật
report/                    phần báo cáo GPU và CPU/evaluation
specs/                     spec gốc
```
