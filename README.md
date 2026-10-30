# GPU Exact kNN (CUDA): V0 CPU, V1 GPU + CPU, V2 full GPU

Repo này tìm **k láng giềng gần nhất, chính xác (exact)** cho **một truy vấn** trên N vector float32 D chiều, dùng bình phương khoảng cách Euclid. Có ba phiên bản theo `specs/MASTER_SPEC.md`, cộng thêm ba bản mở rộng (hai bản GPU tối ưu và một bản CPU đa luồng để làm mốc so sánh mạnh hơn):

| Bản | Tính khoảng cách | Chọn Top-k | Dữ liệu GPU → CPU |
|---|---|---|---|
| **V0** `knn_cpu` | CPU (1 luồng) | CPU `nth_element` + `sort` | — |
| **V1** `knn_gpu_v1` | GPU, mỗi thread 1 vector | CPU `select_topk_cpu` | **N** distances |
| **V2** `knn_gpu_v2` | GPU, mỗi thread 1 vector | GPU, Top-k theo block, nhiều tầng | chỉ **k** `Neighbor` |
| *V1-opt* `knn::opt::knn_gpu_v1_opt` | giống V1 | giống V1 (CPU) | **N** distances |
| *V2-opt* `knn::opt::knn_gpu_v2_opt` | giống V2 | giống V2 | chỉ **k** `Neighbor` |
| *CPU-MT* `knn::opt::knn_cpu_mt` | CPU, mọi luồng phần cứng | top-k mỗi luồng rồi gộp | — |

Public API nằm trong `include/knn_api.hpp`. File này đã freeze và được giữ nguyên đúng như spec.

**V1-opt và V2-opt là phần mở rộng ngoài spec.** Hai hàm này khai báo trong header nội bộ `src/knn_gpu_opt.hpp`, không nằm trong contract đã freeze, và được báo cáo tách riêng khỏi V0/V1/V2. Đầu vào, cách validate, giới hạn k và kết quả giống hệt V1/V2 tương ứng; kernel tính khoảng cách và kernel Top-k cũng dùng chung. V1-opt vẫn copy N distances về và chọn top-k trên CPU, V2-opt vẫn chọn top-k trên GPU. Chỉ có phía host và phần truyền dữ liệu thay đổi:
1. Copy X lên GPU theo từng chunk 4 MiB qua 2 pinned buffer, trên 2 stream. Nhờ vậy H2D của chunk sau chạy chồng lên kernel distance của chunk trước.
2. Bước kiểm tra NaN/Inf của X được gộp vào lúc copy sang pinned buffer, nên X chỉ cần đọc một lần.
3. Bộ nhớ device, pinned buffer, stream và event được cache lại giữa các lần gọi, nên khi chạy ổn định không còn `cudaMalloc`/`cudaFree` 512 MB mỗi lần.

Hướng dẫn tái lập chi tiết (môi trường, từng lệnh, kết quả mong đợi, cách đối chiếu, xử lý lỗi): **[REPRODUCE.md](REPRODUCE.md)**. Có thể chạy lại mọi thứ bằng một lệnh: `bash scripts/reproduce_all.sh`.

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
./build/knn_bench --mode cpu_mt     --N 100000 --D 64 --k 10 --seed 42   # mở rộng: CPU đa luồng
./build/knn_bench --mode gpu_v1     --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v2     --N 100000 --D 64 --k 10 --seed 42
./build/knn_bench --mode gpu_v1_opt --N 100000 --D 64 --k 10 --seed 42   # mở rộng
./build/knn_bench --mode gpu_v2_opt --N 100000 --D 64 --k 10 --seed 42   # mở rộng; --chunk-bytes N để thử kích thước chunk
./build/knn_bench --mode gpu_resident --N 1000000 --D 128 --k 10 --batch 100   # mở rộng: X thường trú trên GPU
./build/knn_bench --suite-resident --queries 1,10,100,1000                     # mở rộng: benchmark kịch bản resident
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

Trên **RTX 3060**, `--verify` cho **299 PASS, 0 FAIL, 0 SKIP**, gồm cả các bản mở rộng V1-opt, V2-opt, CPU-MT và resident (`bench/results/pcie_x16/verify_gpu.txt`). Bản CPU-only cho 89 PASS và 210 SKIP.

Nguồn giá trị kỳ vọng (expected) trong test:
- fixture tính tay, ví dụ T01 5 điểm và T03 với N=k=20;
- dữ liệu dựng theo quy tắc, gồm các trường hợp hòa khoảng cách, trùng vector và toàn số 0;
- oracle brute-force độc lập, sort toàn bộ, không đi qua `nth_element`.

**Không dùng output của GPU làm expected.** Dữ liệu `grid` có tọa độ thuộc {-1,-0.5,0,0.5,1}, nên mọi khoảng cách đều tính chính xác trong float32. Nhờ vậy có thể so khớp chính xác ID, thứ tự và cách phá hòa (tie-break) qua nhiều tầng của V2, kể cả với k=32 và N=65537.

Với dữ liệu float ngẫu nhiên, test áp dụng chính sách sai số `|Δ| ≤ 1e-4 + 1e-4·|ref|` cho khoảng cách. ID chỉ được so chính xác ở những rank mà khoảng cách cách xa các rank lân cận hơn biên sai số. Ngoài ra, test tính lại khoảng cách thật của từng ID trả về (bằng double). T00 kiểm tra rằng bộ checker thực sự bắt được các kết quả sai cố ý: sai thứ tự, trùng ID, sai ID, sai khoảng cách, thiếu phần tử, ID ngoài miền.

T14 ép V1-opt và V2-opt dùng chunk rất nhỏ: 4 byte, 448 byte và 4 KiB, tức hàng nghìn chunk với số dòng lẻ. Test này cũng kiểm tra NaN nằm ở chunk cuối bị từ chối, và lần gọi kế tiếp vẫn chạy đúng.

`compute-sanitizer` (memcheck, racecheck, synccheck, initcheck) trên V1, V2, V1-opt và V2-opt: **64/64 lần chạy đều 0 lỗi** (`bench/results/pcie_x16/sanitizer.txt`).

## Benchmark (số đo thật)

Cả hai máy đều là instance vast.ai với cùng cấu hình: RTX 3060 12 GB (CC 8.6), driver 595.99.02, CUDA 13.2, AMD Ryzen 5 5600X, Ubuntu 24.04, g++ 13.3, bản Release. **Chỉ khác nhau ở link PCIe** giữa CPU và GPU. Cấu hình chạy: 3 lần warm-up, 20 lần lặp, lấy **median**, seed 42, mọi mode dùng cùng X và q.

Bảng đầy đủ (cả hai máy, mọi workload, kèm breakdown từng thành phần) nằm ở **[`bench/results/comparison.md`](bench/results/comparison.md)**, được sinh tự động từ CSV.

### Máy PCIe x16 (`bench/results/pcie_x16/`)

| Workload | V0 CPU | V1 | V2 | *V1-opt* | *V2-opt* | *CPU-MT* | Speedup V1 / **V2** | Speedup *V1-opt* / *V2-opt* / *CPU-MT* |
|---|---:|---:|---:|---:|---:|---:|---|---|
| N=10k, D=32, k=10 | 0.150 ms | 0.294 | 0.294 | 0.172 | 0.157 | 0.093 | 0.51× / **0.51×** | 0.87× / 0.96× / 1.62× |
| N=100k, D=64, k=10 | 3.70 ms | 2.61 | 2.12 | 1.97 | 1.53 | 0.875 | 1.42× / **1.74×** | 1.88× / 2.42× / 4.23× |
| N=1M, D=128, k=10 | 88.5 ms | 65.3 | 55.5 | 40.0 | 30.6 | 16.8 | 1.35× / **1.59×** | 2.21× / 2.89× / 5.25× |

Quét k với N=100k, D=128 và k = 1/5/10/16: V1 đạt 1.42×, V2 1.59–1.63×, V1-opt 2.16–2.18×, V2-opt 2.61–2.68×, CPU-MT 4.77–5.06×.

**Timeline Nsight Systems** của một lần gọi ở workload 1M (`bench/results/pcie_x16/nsys/`, có kèm file `.nsys-rep` để mở bằng Nsight GUI):

![timeline](bench/results/pcie_x16/nsys/fig_timeline.png)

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

- **Thứ quyết định kết quả là đường truyền PCIe, không phải GPU.** Cùng card, cùng CPU, nhưng H2D 512 MB mất 179 ms trên máy x4 (khoảng 2.9 GB/s) và chỉ 33.4 ms trên máy x16 (khoảng 15.4 GB/s, pageable). Nhờ vậy, ở workload 1M, V2 đổi từ chậm hơn CPU (0.43×) thành nhanh hơn CPU (1.59×).
- **Phần tính toán trên GPU gần như không đổi giữa hai máy:** kernel distance 1M×128 mất 3.0 ms, top-k mất 0.31 ms. Top-k trên CPU (phần CPU của V1) mất khoảng 9 ms, nên V2 luôn nhanh hơn V1, và V2-opt luôn nhanh hơn V1-opt. Riêng workload 10k thì V1 ≈ V2 (cùng 0.294 ms), vì top-k trên 10k phần tử chỉ mất 0.02 ms.
- **Bản -opt lấy lại phần overhead của host.** Trên máy x16, khoảng 19 ms trong thời gian V2 ở workload 1M là overhead phía host: quét kiểm tra 512 MB, cấp phát và giải phóng 512 MB. Timeline cho thấy rõ điều này: ở V2, phần việc trên GPU chỉ kéo dài 36.8 ms trong tổng 55.5 ms. Bản -opt gộp và chồng các bước này lại, nên phần việc trên GPU (khoảng 31 ms) gần như trùng với tổng thời gian. Pipeline H2D + distance mất khoảng 30–31 ms cho 512 MB. V1-opt (40.0 ms) chậm hơn V2-opt (30.6 ms) gần đúng bằng thời gian chọn top-k trên CPU (9.05 ms). Chunk 4 MiB là tốt nhất trong các kích thước đã thử với V2-opt (`chunk_sweep_v2_opt.txt`: 1 MiB ≈ 33.0 ms, 4 MiB ≈ 31.0, 16 MiB ≈ 37.4, 64 MiB ≈ 50.0).
- **CPU đa luồng thắng mọi bản GPU trong contract một query mỗi lần gọi.** CPU-MT dùng 12 luồng, chỉ mất 16.8 ms ở workload 1M, nhanh hơn V2-opt (30.6 ms) khoảng 1.8 lần. Lý do: dữ liệu đã sẵn trong RAM, CPU đọc trực tiếp với băng thông bộ nhớ cao hơn nhiều so với đường copy qua PCIe (khoảng 16 GB/s). Với bài toán chỉ có **một query mỗi lần gọi** và X nằm trên host, GPU không thể nhanh hơn thời gian copy X lên. GPU chỉ thực sự có lợi khi X được giữ sẵn trên GPU và phục vụ nhiều query; khi đó phần tính toán chỉ tốn khoảng 3.3 ms cho mỗi query. Mô hình này nằm ngoài contract hiện tại, và đã được đo ở mục "Kịch bản mở rộng" bên dưới: GPU nhanh hơn CPU tốt nhất 6–24×.
- **Workload 10k vẫn thua V0 ở mọi bản GPU**, kể cả V2-opt (0.96×). Với input chỉ 1.3 MB, chi phí cố định của mỗi lần gọi đã lớn hơn toàn bộ thời gian V0 (0.14 ms).

## Kịch bản mở rộng: X thường trú trên GPU + batch query

Theo contract của spec (mỗi lần gọi 1 query, X nằm trên host), mọi bản GPU đều bị chặn dưới bởi thời gian copy X qua PCIe, nên CPU đa luồng thắng. Trong thực tế, các hệ thống tìm kiếm vector như FAISS không chạy theo cách đó: chúng **nạp X lên GPU một lần** rồi trả lời nhiều query. `knn::resident::GpuIndex` (`src/cuda_resident.cu`) cài đặt kịch bản này:

- **Kernel khoảng cách coalesced:** với batch nhỏ (< 8 query), mỗi warp xử lý một dòng, mỗi bước cả warp đọc một đoạn 128 byte liền nhau. Với batch lớn, mỗi block tính một ô 64 dòng × 64 query trong shared memory, nên mỗi phần tử X đọc từ DRAM được dùng lại cho 64 query. Khoảng cách tính trực tiếp bằng Σ(x−q)², không dùng công thức khai triển, nên không bị mất chính xác do triệt tiêu.
- **Top-k theo batch:** mỗi thread giữ 16 ứng viên đã sắp xếp trong thanh ghi, nên mỗi block chọn từ 4096 ứng viên. Mọi query của batch được xử lý trong cùng một lần launch. Thuật toán vẫn exact và vẫn dùng thứ tự `(distance2, id)`.
- **So sánh công bằng:** đối thủ là CPU tốt nhất ở từng cột, gồm CPU-MT gọi từng query và `cpu_batch` (chia khối X vừa cache rồi dùng lại cho mọi query, AVX2 qua `-march=native`, dùng mọi luồng). Dữ liệu cũng nằm sẵn trong RAM. Thời gian nạp X lên GPU một lần được ghi riêng.

Thời gian trung bình **mỗi query** (ms), máy PCIe x16, N=1M, D=128, k=10 (`bench/results/pcie_x16/resident/`):

| | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU nhanh nhất (CPU-MT hoặc CPU batch) | 15.3 | 4.14 | 3.51 | 3.51 |
| GPU resident, kernel thread-per-row của spec | 2.77 | 2.73 | 2.75 | 2.74 |
| **GPU resident, kernel coalesced/tiled** | **1.61** | **0.681** | **0.216** | **0.212** |
| **Speedup so với CPU nhanh nhất** | **9.6×** | **6.1×** | **16.2×** | **16.6×** |

Với N=100k, D=64, speedup lần lượt là 6.1× / 5.5× / 15.1× / 23.9×. Nạp X lên GPU một lần mất 51.5 ms (1M) và 2.4 ms (100k), được bù lại chỉ sau khoảng **4 query**. Kernel coalesced/tiled nhanh hơn kernel thread-per-row 1.4–1.7× khi chỉ có 1 query và 12–14× khi batch ≥ 100. Bảng đầy đủ ở [`bench/results/pcie_x16/resident/resident.md`](bench/results/pcie_x16/resident/resident.md).

![resident](bench/results/pcie_x16/resident/fig_resident.png)

Tính đúng: test T15 so mọi query của batch với oracle, chạy với cả 4 kernel, với tile và batch query bị cắt lẻ. Mọi lần chạy trong benchmark đều được verify. `compute-sanitizer` báo 36/36 lần chạy 0 lỗi (`resident/sanitizer_resident.txt`).

## Trả lời phản biện

[`bench/results/pcie_x16/review/REVIEW.md`](bench/results/pcie_x16/review/REVIEW.md) tổng hợp số đo thật cho các câu hỏi phản biện thường gặp:
- so sánh với **FAISS** CPU/GPU làm thước đo bên ngoài;
- hiệu suất kernel so với giới hạn phần cứng (kernel warp-per-row đạt **93% băng thông đỉnh**);
- quét N từ 1k đến 3M để tìm điểm GPU bắt đầu thắng;
- độ ổn định qua 4 seed, kèm p5/p95;
- **kết quả exact đến từng bit ở N = 1M** cho cả 7 mode;
- xung nhịp GPU.

Chạy lại bằng `scripts/run_review_experiments.sh` rồi `scripts/review_report.py`.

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
| V0 chạy 1 luồng | Đây là baseline tuần tự đúng như đề, không cố tình làm chậm, build `-O3`. CPU-MT (12 luồng) nhanh hơn V0 khoảng 5× và nhanh hơn mọi bản GPU trên máy này. Speedup chính thức vẫn tính so với V0 theo spec. |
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
src/cpu_knn_mt.cpp         CPU-MT (mở rộng): CPU đa luồng
src/cuda_resident.cu       GpuIndex (mở rộng): X thường trú, kernel coalesced/tiled, top-k theo batch
src/cpu_batch.cpp          CPU batch (mở rộng): đối thủ CPU cho kịch bản resident (-march=native)
src/knn_resident.hpp       khai báo nội bộ của kịch bản resident
bench/resident_bench.*     harness benchmark kịch bản resident
src/knn_gpu_opt.hpp        khai báo nội bộ của V1-opt / V2-opt
src/gpu_unavailable.cpp    chỉ dùng cho bản -DKNN_ENABLE_CUDA=OFF (hàm GPU throw)
src/knn_validate.hpp, src/cuda_common.cuh, src/datagen.hpp, src/gpu_info.hpp   helper nội bộ
src/main.cpp               CLI knn_bench
tests/                     bộ test độc lập (+ checker dùng chung cho benchmark)
bench/benchmark.*          harness benchmark
bench/results/pcie_x4/     số đo thật, máy PCIe x4 (CSV, log, verify, system info, hình)
bench/results/pcie_x16/    số đo thật, máy PCIe x16 (có V1-opt, V2-opt, CPU-MT, sanitizer, chunk sweep, nsys/)
bench/results/comparison.md  bảng so sánh V0/V1/V2 sinh từ CSV
scripts/plot.py            vẽ biểu đồ từ CSV thật
scripts/make_table.py      sinh bảng so sánh từ CSV thật
scripts/nsys_timeline.py   trích và vẽ timeline một lần gọi từ trace Nsight Systems
scripts/resident_report.py bảng và biểu đồ cho kịch bản resident
scripts/reproduce_all.sh   chạy lại toàn bộ thí nghiệm và sinh lại mọi bảng/hình (xem REPRODUCE.md)
scripts/compare_runs.py    so sánh một lần chạy tái lập với kết quả công bố
bench/results/pcie_x16_repro/ lần chạy tái lập + REPRO_CHECK.md
report/                    phần báo cáo GPU và CPU/evaluation
specs/                     spec gốc
```
