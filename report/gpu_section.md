# Phần GPU (V1 distance và V2 full GPU)

Mọi số liệu dưới đây lấy từ lần chạy thật trên **NVIDIA GeForce RTX 3060** (CC 8.6, 28 SM, 12 GB), driver 595.99.02, CUDA 13.2, trên hai máy vast.ai giống hệt nhau, chỉ khác link PCIe: **x4** (`bench/results/pcie_x4/`) và **x16** (`bench/results/pcie_x16/`). Mục 1–7 dùng số của máy x4; mục 8–9 so sánh với máy x16 và bản mở rộng V2-opt.

## 1. Luồng dữ liệu V0, V1, V2

```
V0:  host X,q ──CPU distance──▶ N dist ──CPU nth_element+sort──▶ k
V1:  host X,q ──H2D──▶ [GPU distance kernel] ──D2H N dist──▶ CPU select_topk ──▶ k
V2:  host X,q ──H2D──▶ [GPU distance] ─▶ [block top-k]×tầng ─▶ [final] ──D2H k Neighbor──▶ k
```

V1 cố ý copy toàn bộ N distances về CPU, nên đây là baseline tách riêng giai đoạn, không phải full GPU. Ở V2, CPU chỉ validate, cấp phát, launch kernel, đồng bộ và copy k kết quả cuối. CPU không chọn ứng viên nào.

## 2. Kernel khoảng cách (`src/cuda_distances.cu`)

- Mỗi thread xử lý 1 vector: `i = blockIdx.x*256 + threadIdx.x`, có điều kiện `i < N`. Grid gồm `ceil(N/256)` block, mỗi block 256 thread.
- Mỗi thread duyệt tuần tự dòng `X[i*D .. i*D+D)`, chỉ số tính bằng `size_t`. Vector `q` được mọi thread đọc ở cùng một địa chỉ, nên cache phát (broadcast) cho cả warp.
- Với N=1M, D=128, kernel mất 3.03 ms để đọc 512 MB, tức khoảng 169 GB/s, bằng khoảng 47% băng thông lý thuyết 360 GB/s của 3060. Do mỗi thread đọc một dòng riêng nên truy cập bộ nhớ không coalesced. Spec yêu cầu giữ thiết kế 1-thread-per-vector và chưa tối ưu.
- FMA: nvcc có thể gộp `acc += diff*diff` thành `fmaf`, nên kết quả khác CPU một chút do làm tròn. Trên dữ liệu [-1,1], sai lệch lớn nhất đo được là 6.2e-6 với N=10000, D=32 (test GD).

## 3. Top-k theo block (`src/cuda_topk.cu`, `block_topk_kernel`)

- Mỗi block có B=256 thread và quản lý tối đa 256 ứng viên, mỗi thread giữ một ứng viên `(distance2, id)` trong thanh ghi. Vị trí vượt quá n được pad bằng sentinel `(INF, INT_MAX)`, nên không có lần đọc nào ngoài vùng nhớ (OOB).
- Bộ so sánh dùng thứ tự chặt `(distance2, id)`, giống hệt CPU. Sentinel luôn đứng sau mọi ứng viên hợp lệ, vì ID hợp lệ luôn nhỏ hơn N ≤ INT_MAX.
- Block chạy **k vòng argmin song song**. Mỗi vòng gồm:
  1. warp shuffle tìm argmin trong từng warp (5 bước);
  2. lane 0 của mỗi warp ghi kết quả vào shared memory, sau đó `__syncthreads()`;
  3. warp 0 tìm argmin trong 8 giá trị của 8 warp; thread 0 ghi `out[block*k + r]` và ghi `s_winner = slot`; sau đó `__syncthreads()`;
  4. thread nào giữ đúng `slot` thắng thì tự đặt mình thành sentinel.

  **Slot** (vị trí trong block) đi kèm giá trị suốt quá trình reduction, tách biệt với ID gốc. Nhờ vậy chỉ đúng ô thắng bị loại, không xóa nhầm các ứng viên khác có cùng khoảng cách. Mọi thread đi qua cùng số lần `__syncthreads()`, không có barrier nào nằm trong nhánh rẽ.
- Mỗi block ghi ra **đúng k slot**. Nếu block có ít hơn k ứng viên hợp lệ, các slot còn lại là sentinel. Điều này hợp lệ ở các tầng trung gian.

**Vì sao vẫn exact:** nếu block loại ứng viên x thì trong chính block đó đã có ít nhất k ứng viên nhỏ hơn x theo thứ tự `(d, id)`. Như vậy x không thể nằm trong Top-k toàn cục. Áp dụng lập luận này cho từng tầng thì tập ứng viên còn lại luôn chứa Top-k toàn cục.

## 4. Lặp nhiều tầng

```
count = N
nếu N ≤ 256: final kernel (1 block) đọc thẳng mảng distances → k kết quả
ngược lại:  tầng 0 đọc distances (id = index) → ceil(N/256)·k ứng viên
            while count > 256: tầng tiếp theo (ping-pong buffer), count' = ceil(count/256)·k < count
            final kernel (1 block, count ≤ 256) → k Neighbor → D2H
```

Vì k ≤ 32 < 256 nên mỗi tầng luôn thu nhỏ tập ứng viên, và host kiểm tra điều này bằng `logic_error`. Ví dụ với N=1M, k=32, số ứng viên qua các tầng là 1,000,000 → 125,024 → 15,648 → 1,984 → 256 → 32. ID gốc được mang theo qua mọi tầng, và tie-break luôn dùng ID gốc, không dùng chỉ số trong tầng. Sau khi D2H, host kiểm tra lại bất biến: cả k ID đều thuộc [0, N), nghĩa là không có sentinel. Đây chỉ là kiểm tra, không phải bước chọn lọc.

## 5. Kiểm lỗi và quản lý tài nguyên

`KNN_CUDA_CHECK` bọc mọi lời gọi API CUDA, và `cudaGetLastError()` được gọi sau mỗi lần launch. Khi có lỗi, code throw `std::runtime_error` kèm tên API, mã lỗi, file và dòng. `DeviceBuffer<T>` và `Event` là RAII nên bộ nhớ được giải phóng cả khi có exception. Đã chạy `compute-sanitizer` với memcheck, racecheck, synccheck và initcheck trên N=20, 257, 1003, 70000, k tới 32: kết quả 0 lỗi.

## 6. Số liệu thành phần trên máy PCIe x4 (CUDA events, median 20 lần)

| Workload | H2D | distance | top-k (V2) | D2H V1 (N dist) | D2H V2 (k) | V2 end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| 10k×32, k=10 | 0.502 | 0.014 | 0.021 | 0.030 | 0.011 | 0.708 |
| 100k×64, k=10 | 9.02 | 0.130 | 0.042 | 0.155 | 0.012 | 10.06 |
| 1M×128, k=10 | 179.2 | 3.03 | 0.292 | 1.28 | 0.015 | 201.3 |

Quét k với N=100k, D=128: top-k mất 0.013 / 0.025 / 0.043 / 0.070 ms ứng với k = 1 / 5 / 10 / 16.

## 7. Bottleneck và đánh đổi

- **Truyền dữ liệu chiếm phần lớn thời gian.** H2D chiếm 71% (10k), 90% (100k) và 89% (1M) thời gian end-to-end của V2. Với 512 MB, tốc độ chỉ khoảng 2.9 GB/s vì đây là pageable memory và GPU chạy link PCIe x4. Mỗi lần gọi API lại copy toàn bộ X, nên tính toán trên GPU không bù lại được chi phí này.
- **Phần tính toán trên GPU thì nhanh.** Distance kernel 1M×128 mất 3.03 ms. Top-k trên GPU mất 0.29 ms, trong khi `select_topk_cpu` trên cùng N distances mất 8.9 ms. V2 còn bỏ được bước D2H 4 MB distances (1.28 ms) của V1. Nhờ đó V2 nhanh hơn V1 ở mọi workload: 10.4 ms ở 1M, 0.6 ms ở 100k.
- **k tăng thì top-k chậm hơn.** Mỗi vòng có 2 lần `__syncthreads()` và k vòng chạy nối tiếp, nên thời gian top-k tăng gần tuyến tính theo k (0.013 → 0.070 ms từ k=1 đến k=16). Số tầng tăng theo log₂₅₆(N), mỗi tầng tốn thêm một lần launch kernel.
- **N nhỏ thì chi phí cố định lấn át.** Ở 10k, chi phí launch, cấp phát và copy nhỏ (khoảng 0.7 ms) đã lớn hơn toàn bộ thời gian V0 (0.14 ms).
- **Ngoài phạm vi spec, nhưng là hướng cải thiện:** dùng pinned memory, giữ X thường trú trên GPU cho nhiều query, batch nhiều query, kernel distance có truy cập coalesced (tiling bằng shared memory), hoặc dùng máy có PCIe x16. Hai hướng đầu tiên và máy x16 đã được thử ở mục 8–9.

## 8. Cùng code, máy PCIe x16

Cùng mã nguồn, cùng RTX 3060 và Ryzen 5600X, chỉ khác link PCIe x16 (tối đa Gen4). Median 20 lần chạy:

| Workload | H2D V2 | distance | top-k | V2 end-to-end | V0 CPU | Speedup V2 |
|---|---:|---:|---:|---:|---:|---:|
| 10k×32, k=10 | 0.101 | 0.012 | 0.019 | 0.294 | 0.150 | 0.51× |
| 100k×64, k=10 | 1.19 | 0.138 | 0.044 | 2.12 | 3.70 | **1.74×** |
| 1M×128, k=10 | 33.4 | 3.00 | 0.313 | 55.5 | 88.5 | **1.59×** |

H2D 512 MB giảm từ 179 ms xuống 33.4 ms, tương đương khoảng 15.4 GB/s với pageable memory. Thời gian các kernel gần như không đổi. Như vậy cùng một bản V2 đã đổi từ thua CPU (0.43×) sang thắng CPU (1.59×), và điều quyết định là đường truyền PCIe chứ không phải GPU. Khi H2D đã nhanh, overhead phía host trở thành phần đáng kể: khoảng 34% thời gian V2 ở 1M (≈ 19 ms) dùng cho quét kiểm tra NaN/Inf trên 512 MB và cho `cudaMalloc`/`cudaFree` 512 MB mỗi lần gọi.

## 9. Bản mở rộng V1-opt / V2-opt (ngoài spec, `src/cuda_opt.cu`)

Hai bản này **không thay đổi contract**: đầu vào, cách validate, k ≤ 32 và kết quả đều giống V1/V2 tương ứng. Cả hai dùng chung một hàm pipeline (`enqueue_distance_pipeline`) và dùng lại đúng distance kernel của V1/V2. Sau pipeline, **V1-opt** copy cả N distances về host rồi gọi `select_topk_cpu` giống V1; **V2-opt** chạy `launch_hierarchical_topk` trên GPU và chỉ copy về k kết quả, giống V2. Các thay đổi đều nằm ở phía host:

1. **Pipeline theo chunk:** X được chia thành các chunk 4 MiB. Với chunk c, host copy dữ liệu vào pinned buffer `c mod 2` và đồng thời kiểm tra NaN/Inf trong cùng vòng lặp. Sau đó `cudaMemcpyAsync` đưa chunk lên GPU và launch distance kernel cho các dòng của chunk, cả hai trên stream `c mod 2`. Trước khi ghi đè một pinned buffer, host chờ event báo H2D trước đó từ buffer này đã xong. Nhờ vậy việc copy vào staging trên CPU, DMA H2D và kernel của các chunk khác nhau chạy chồng lên nhau. Cuối cùng stream 0 chờ stream 1 qua event rồi chạy Top-k.
2. **Bộ nhớ dùng lại:** device buffer, pinned buffer, stream và event được cache theo kiểu chỉ tăng kích thước, có mutex bảo vệ, và giải phóng bằng `release_gpu_opt_resources()`.
3. **Tính đúng:** test T14 ép chunk 4 B, 448 B và 4 KiB (hàng nghìn chunk, số dòng lẻ) cho cả hai bản và so với oracle. Test cũng kiểm tra NaN nằm ở chunk cuối bị từ chối, sau đó lần gọi tiếp theo vẫn đúng. Bộ test chung (T01–T13) cũng chạy trên cả V1-opt và V2-opt. Kết quả 232/232 PASS, compute-sanitizer 0 lỗi.

Đã thử nhiều kích thước chunk với V2-opt ở workload 1M×128 (mỗi kích thước 3 lần, `bench/results/pcie_x16/chunk_sweep_v2_opt.txt`): 1 MiB ≈ 33.0 ms, **4 MiB ≈ 31.0 ms**, 16 MiB ≈ 37.4 ms, 64 MiB ≈ 50.0 ms. Chunk lớn chồng việc kém hơn (chunk đầu và chunk cuối không có gì chạy song song). Nhiều khả năng chunk nhỏ còn có lợi vì vừa trong cache L3 32 MB của CPU, nhưng điểm này chưa được đo trực tiếp.

| Workload (máy x16, ms) | V1 | V1-opt | V2 | V2-opt | Speedup V1-opt | Speedup V2-opt |
|---|---:|---:|---:|---:|---:|---:|
| 10k×32, k=10 | 0.294 | 0.172 | 0.294 | 0.157 | 0.87× | 0.96× |
| 100k×64, k=10 | 2.61 | 1.97 | 2.12 | 1.53 | 1.88× | 2.42× |
| 1M×128, k=10 | 65.3 | 40.0 | 55.5 | 30.6 | 2.21× | **2.89×** |

Ở workload 1M, pipeline H2D + distance mất 30.2–30.6 ms cho 512 MB, tức khoảng 17 GB/s. Phần còn lại của V1-opt (9.05 ms) gần như đúng bằng thời gian `select_topk_cpu` trên 1M distances (9.05 ms). Như vậy, sau khi bỏ hết overhead phía host, chênh lệch giữa V1-opt và V2-opt chính là cái giá của việc chọn top-k trên CPU. Con số này đã gồm cả việc copy vào staging trên CPU và bước kiểm tra NaN/Inf. Speedup trong bảng là của **các bản mở rộng**, được báo cáo tách riêng và không thay cho speedup V1/V2 theo spec. Bảng đầy đủ nằm ở `bench/results/comparison.md`.

## 10. Timeline Nsight Systems

Dùng `nsys profile --trace=cuda` cho một lần gọi ở workload 1M×128, k=10, sau 1 lần warm-up. `scripts/nsys_timeline.py` trích các sự kiện memcpy và kernel của lần gọi cuối rồi vẽ ra `bench/results/pcie_x16/nsys/fig_timeline.png`. Các file `.nsys-rep` gốc nằm cùng thư mục, mở được bằng Nsight Systems GUI.

- **V1/V2:** một lần H2D 512 MB liền mạch (33.4 ms), sau đó mới tới distance kernel (3.0 ms). V2 có thêm 4 kernel top-k (stage 0 mất 0.29 ms, các tầng sau mỗi tầng khoảng 0.005–0.015 ms) và D2H 80 byte; V1 thì D2H 4 MB. Phần việc trên GPU kéo dài khoảng 37 ms, trong khi tổng thời gian là 55–65 ms. Khoảng chênh đó là thời gian host làm việc trước và sau, khi GPU đứng yên.
- **V1-opt/V2-opt:** khoảng 122 chunk H2D 4 MiB được xếp luân phiên trên 2 stream. Mỗi distance kernel chạy ngay sau H2D của chunk tương ứng và chồng lên H2D của chunk kế tiếp. Các H2D không chạy chồng lên nhau vì GPU chỉ có một copy engine theo chiều H2D. Giữa các chunk có những khe hở nhỏ, là lúc copy engine chờ CPU chép xong chunk tiếp theo vào pinned buffer. Như vậy pipeline hiện bị giới hạn chung bởi tốc độ staging trên CPU và băng thông PCIe. Phần việc trên GPU kéo dài khoảng 31 ms, gần bằng tổng thời gian, nên overhead phía host đã được giấu gần hết.

## 11. So với CPU đa luồng

Bản mở rộng CPU-MT (`src/cpu_knn_mt.cpp`, 12 luồng trên Ryzen 5600X) mất 16.8 ms ở workload 1M, nhanh hơn mọi bản GPU. Lý do: X đã nằm sẵn trong RAM, CPU đọc trực tiếp với băng thông bộ nhớ cao hơn nhiều so với đường PCIe khoảng 16 GB/s mà GPU phải dùng. Với contract một query mỗi lần gọi và X nằm trên host, giới hạn dưới của mọi bản GPU chính là thời gian copy X lên (khoảng 30 ms cho 512 MB), lớn hơn toàn bộ thời gian của CPU-MT. Lợi thế thật của GPU (distance + top-k chỉ khoảng 3.3 ms) chỉ phát huy khi X được giữ sẵn trên GPU cho nhiều query.

## 12. Kịch bản mở rộng: X thường trú trên GPU, batch query, kernel coalesced (`src/cuda_resident.cu`)

**Đổi giả định so với spec:** X được nạp lên GPU một lần (`GpuIndex`, mất 51.5 ms ở 1M×128), sau đó mỗi lần gọi trả lời Q query. Đây là cách các hệ thống tìm kiếm vector thực tế vận hành. Kết quả của mục này không thay cho V0/V1/V2.

- **Kernel warp-per-row** (dùng khi < 8 query): mỗi warp xử lý một dòng, mỗi lane lấy các phần tử j = lane, lane+32, … nên mỗi bước cả warp đọc đúng một đoạn 128 byte liền nhau, sau đó cộng dồn bằng `__shfl_xor_sync`. Với 1 query ở 1M×128, kernel này cùng top-k mất 1.61 ms, so với 2.77 ms khi dùng kernel thread-per-row của spec trên cùng dữ liệu đã nằm trên GPU.
- **Kernel tiled** (dùng khi ≥ 8 query): block 16×16 thread tính một ô 64 dòng × 64 query; mỗi thread giữ 4×4 bộ cộng dồn. X và Q được đưa vào shared memory theo từng lát 16 chiều (có pad +1 để tránh bank conflict). Mỗi phần tử X đọc từ DRAM được dùng cho 64 query, nên kernel chuyển từ bị giới hạn băng thông sang bị giới hạn tính toán. Khoảng cách vẫn tính trực tiếp Σ(x−q)² để giữ độ chính xác.
- **Top-k theo batch:** `blockIdx.y` là chỉ số query. Mỗi thread nạp 16 ứng viên (đọc liền mạch), sắp xếp bằng mạng odd-even transposition hoàn toàn trong thanh ghi, rồi block chạy k vòng argmin trên các phần tử đầu danh sách của từng thread; thread thắng tiến con trỏ đầu lên một. Mỗi block chọn từ 4096 ứng viên, nên 1M ứng viên chỉ cần 2 tầng (1M → 245 block × k → 1 block). Lập luận exact giống V2: mọi ứng viên bị loại đều có ít nhất k ứng viên nhỏ hơn trong cùng block.

Thời gian mỗi query (ms), 1M×128, k=10, máy x16:

| Q | CPU nhanh nhất | GPU resident (thread-row) | GPU resident (coalesced/tiled) | Speedup so với CPU nhanh nhất |
|---:|---:|---:|---:|---:|
| 1 | 15.3 (CPU-MT) | 2.77 | 1.61 | 9.6× |
| 10 | 4.14 (CPU batch) | 2.73 | 0.681 | 6.1× |
| 100 | 3.51 (CPU batch) | 2.75 | 0.216 | 16.2× |
| 1000 | 3.51 (CPU batch) | 2.74 | 0.212 | 16.6× |

Kernel thread-per-row không được lợi gì từ batch (khoảng 2.75 ms mỗi query ở mọi Q), vì mỗi query vẫn phải đọc lại toàn bộ 512 MB. Kernel tiled thì giảm còn 0.21 ms mỗi query: 512 MB × 1000 query được xử lý trong 212 ms, nhờ X được dùng lại trong shared memory. Bảng đầy đủ cho cả 100k×64 ở `bench/results/pcie_x16/resident/resident.md`. Tính đúng được kiểm tra bằng T15 (26 case, mọi query so với oracle) và sanitizer (36/36 lần chạy 0 lỗi).

Không tuyên bố đã cài đặt WarpSelect, và không lấy thời gian kernel đơn lẻ để kết luận về hiệu năng toàn pipeline.
