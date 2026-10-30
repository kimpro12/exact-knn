# Phần CPU baseline và đánh giá thực nghiệm

## 1. Bài toán và ví dụ

Cho X gồm N vector float32 D chiều (row-major) và một truy vấn q, cần trả về k cặp `(distance2, id)` có `distance2 = Σ(X[i,j] − q[j])²` nhỏ nhất. Thứ tự là `(distance2 tăng dần, id tăng dần)`, không dùng epsilon. Ví dụ với X = {(0,0),(1,1),(4,4),(2,0),(0,3)}, q = (0,1), các khoảng cách là d² = [1, 1, 25, 5, 4]. Với k=2, kết quả là ID 0 và 1, cùng d² = 1, xếp theo ID tăng dần. Ví dụ này là test T01 và đều PASS trên cả 3 mode.

## 2. V0 (`src/cpu_knn.cpp`)

- Validate trước khi tính: N, D ≥ 1; `X.size() == N·D`, phép nhân thực hiện trên `size_t` và có kiểm tra overflow; `q.size() == D`; 1 ≤ k ≤ N; mọi giá trị đều hữu hạn. Nếu vi phạm thì throw `std::invalid_argument` hoặc `std::overflow_error`.
- Tính khoảng cách bằng vòng lặp float32 thuần, chạy 1 luồng, build `-O3`, không cố tình làm chậm.
- `select_topk_cpu`: dùng `std::nth_element` khi k < N, sau đó `std::sort` k phần tử đầu; nếu k == N thì sort toàn bộ. Phần này dùng chung cho V1.
- V1 (`src/gpu_v1_wrapper.cpp`) kiểm tra shape và k ≤ min(N, 32) trước, nên không tốn công copy dữ liệu khi k không hợp lệ. Sau đó gọi `gpu_compute_distances` rồi `select_topk_cpu`.

## 3. Ma trận test và kết quả quan sát được

Chạy `knn_bench --verify --seed 42` trên RTX 3060 cho kết quả **232 PASS, 0 FAIL, 0 SKIP** (`bench/results/pcie_x16/verify_gpu.txt`). Con số này gồm cả hai bản mở rộng `gpu_v1_opt` và `gpu_v2_opt`: chúng chạy toàn bộ T01–T13 giống V1/V2, cộng thêm T14 (chunk rất nhỏ). Trước khi có các bản -opt, máy x4 cho 130/130 PASS. Bản CPU-only cho 43 PASS, 0 FAIL, 189 SKIP; các case GPU SKIP kèm lý do "built with KNN_ENABLE_CUDA=OFF".

| ID | Input | Expected | cpu | gpu_v1 (và _opt) | gpu_v2 (và _opt) |
|---|---|---|---|---|---|
| T00 | kết quả sai cố ý (6 loại) | checker bắt được hết | PASS | — | — |
| T01 | N5 D2, k=2 và k=5 | ID 0,1 với d² = 1; thứ tự đầy đủ 0,1,4,3,2 | PASS | PASS | PASS |
| T02 | N1 D1 k1 | (d²=1, ID 0) | PASS | PASS | PASS |
| T03 | N20 D4 k20 | ID tại rank m là 3m mod 20 | PASS | PASS | PASS |
| T04 | N10k D32 k1, dòng 7777 = q | (0, 7777) | PASS | PASS | PASS |
| T05 | khoảng cách bằng nhau, vắt qua ranh giới block, k=10/32 | ID nhỏ đứng trước | PASS | PASS | PASS |
| T06 | vector trùng nhau (ID 10, 150, 290) | giữ đủ cả 3, d² = 0 | PASS | PASS | PASS |
| T07 | toàn số 0, q = 0 và q = 0.5 | ID 0..15 | PASS | PASS | PASS |
| T08/T09 | N=257, 258, 1003 (block cuối còn 1, 2, 235 phần tử) | khớp oracle, ID cài sẵn có mặt | PASS | PASS | PASS |
| T10 | random seed 42, 10k×32 và 100k×64 | CPU khớp chính xác oracle; GPU khớp trong tolerance | PASS | PASS | PASS |
| T11 | k = 1/5/10/16/20/32, N tới 100k, 65537 | khớp chính xác oracle (dữ liệu grid) | PASS | PASS | PASS |
| T12 | k = 0, −1, N+1; k = 33 | throw lỗi; riêng k=33 thì GPU từ chối, CPU chấp nhận | PASS | PASS | PASS |
| T13 | sai shape, N/D = 0, INT_MAX, NaN, ±Inf | throw lỗi rõ ràng | PASS | PASS | PASS |
| T14 | V1-opt/V2-opt với chunk 4 B / 448 B / 4 KiB; NaN nằm ở chunk cuối | khớp chính xác oracle; NaN bị từ chối, lần gọi sau vẫn đúng | — | PASS (`gpu_v1_opt`) | PASS (`gpu_v2_opt`) |
| GD | `gpu_compute_distances` với N = 1/5/257/1003/10000 | sai lệch ≤ tolerance, lớn nhất 6.2e-6 | — | PASS | — |

Oracle được viết độc lập: tính khoảng cách float rồi `std::sort` toàn bộ. Expected không bao giờ lấy từ output GPU. Dữ liệu `grid` có tọa độ thuộc {-1,-0.5,0,0.5,1}, nên mọi khoảng cách đều là bội của 0.25 và tính chính xác trong float32. Nhờ vậy có thể so khớp chính xác ID và thứ tự tie-break qua nhiều tầng.

## 4. Môi trường benchmark (`bench/results/*/system_info.txt`)

AMD Ryzen 5 5600X (12 luồng logic), RAM 32 GB, Ubuntu 24.04.5 (kernel 6.8), g++ 13.3, bản Release. GPU là RTX 3060 12 GB, CC 8.6, driver 595.99.02, CUDA runtime/nvcc 13.2. Đã đo trên hai instance vast.ai có cấu hình giống hệt nhau, **chỉ khác link PCIe**: máy x4 (`pcie_x4`) và máy x16, tối đa Gen4 (`pcie_x16`). Mục 6–7 dưới đây là số của máy x4; mục 9 là máy x16.

## 5. Phương pháp đo

Cả 3 mode dùng cùng X và q (sinh bằng splitmix64, seed 42, giá trị trong [-1,1]). Chạy 3 lần warm-up, sau đó 20 lần lặp có tính giờ và lấy median. Thời gian end-to-end đo bằng `steady_clock` bao trọn lời gọi API. Thời gian sinh dữ liệu và oracle không nằm trong cửa sổ đo. Mỗi lần chạy đều được verify lại so với V0. Speedup = median(T_CPU) / median(T_mode).

## 6. Kết quả trên máy PCIe x4 (median, ms)

| Workload | V0 CPU | V1 | V2 | V1 CPU top-k (component) | Speedup V1 | **Speedup V2** |
|---|---:|---:|---:|---:|---:|---:|
| 10k × 32, k=10 | 0.138 | 0.730 | 0.708 | 0.020 | 0.19× | **0.19×** |
| 100k × 64, k=10 | 3.47 | 10.64 | 10.06 | 0.415 | 0.33× | **0.35×** |
| 1M × 128, k=10 | 85.6 | 211.7 | 201.3 | 8.94 | 0.40× | **0.43×** |
| 100k × 128, k=1 | 8.18 | 21.18 | 20.34 | 0.596 | 0.39× | 0.40× |
| 100k × 128, k=5 | 8.26 | 21.33 | 20.52 | 0.596 | 0.39× | 0.40× |
| 100k × 128, k=10 | 8.03 | 21.19 | 20.37 | 0.596 | 0.38× | 0.39× |
| 100k × 128, k=16 | 8.13 | 21.22 | 20.42 | 0.596 | 0.38× | 0.40× |

Các biểu đồ: `bench/results/pcie_x4/fig_latency.png`, `fig_speedup.png`, `fig_breakdown_v2.png`.

## 7. Phân tích

- **Trên máy x4, GPU chậm hơn CPU khi tính end-to-end ở mọi cấu hình.** Mỗi lần gọi API phải copy toàn bộ X lên GPU, và H2D chiếm 71–90% thời gian V2. Ở 1M×128, việc copy 512 MB mất 179 ms (khoảng 2.9 GB/s, pageable memory, PCIe x4), trong khi V0 làm xong mọi thứ trong 85.6 ms.
- **Speedup tăng dần theo N** (0.19× → 0.35× → 0.43×), vì chi phí cố định (launch kernel, cấp phát, đồng bộ) được chia trên nhiều dữ liệu hơn. Tuy vậy, với băng thông PCIe hiện tại, tỉ lệ này vẫn bị chặn trên bởi tỉ số giữa tốc độ CPU tính khoảng cách và tốc độ copy H2D.
- **V2 nhanh hơn V1 ở mọi workload.** Top-k trên GPU mất 0.29 ms, so với 8.9 ms trên CPU. Lượng dữ liệu D2H giảm từ N float xuống còn k cặp, tức từ 1.28 ms xuống 0.015 ms ở 1M.
- **k không ảnh hưởng đáng kể đến end-to-end.** Từ k=1 đến k=16, thời gian top-k của V2 tăng từ 0.013 lên 0.070 ms, nhưng phần này rất nhỏ so với khoảng 18 ms H2D.
- **Kết quả này không có nghĩa GPU vô dụng.** Nếu X được nạp lên GPU một lần rồi phục vụ nhiều query, phần tính toán chỉ tốn khoảng 3.3 ms cho mỗi query 1M×128. Tuy nhiên, mô hình đó nằm ngoài contract của API hiện tại nên không được đưa vào phần so sánh speedup.

## 8. Giới hạn

V0 là baseline chạy 1 luồng. GPU chỉ hỗ trợ k ≤ 32. Mỗi lần gọi chỉ xử lý 1 query và copy lại X. CPU và GPU không khớp nhau đến từng bit (do FMA). Số liệu chỉ đúng cho hai máy đã đo, và kết luận phụ thuộc mạnh vào đường truyền PCIe (xem mục 9).

## 9. Cùng code trên máy PCIe x16 (+ bản mở rộng V1-opt, V2-opt)

Dữ liệu ở `bench/results/pcie_x16/`. Cấu hình chạy giống mục 5: 3 lần warm-up, 20 lần lặp, lấy median, mọi lần chạy đều `verified=yes`.

| Workload | V0 CPU | V1 | V2 | *V1-opt* | *V2-opt* | Speedup V1 | **Speedup V2** | *Speedup V1-opt* | *Speedup V2-opt* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10k × 32, k=10 | 0.136 | 0.305 | 0.308 | 0.174 | 0.159 | 0.45× | **0.44×** | 0.78× | 0.86× |
| 100k × 64, k=10 | 3.48 | 2.62 | 2.38 | 1.99 | 1.53 | 1.33× | **1.46×** | 1.75× | 2.28× |
| 1M × 128, k=10 | 86.1 | 65.0 | 57.5 | 40.4 | 30.9 | 1.32× | **1.50×** | 2.13× | 2.79× |
| 100k × 128, k=1 | 8.45 | 6.16 | 5.43 | 3.91 | 3.20 | 1.37× | 1.56× | 2.16× | 2.64× |
| 100k × 128, k=5 | 8.11 | 5.91 | 5.42 | 3.91 | 3.18 | 1.37× | 1.50× | 2.07× | 2.55× |
| 100k × 128, k=10 | 8.13 | 5.91 | 5.46 | 3.90 | 3.22 | 1.38× | 1.49× | 2.09× | 2.53× |
| 100k × 128, k=16 | 8.11 | 5.93 | 5.47 | 3.91 | 3.24 | 1.37× | 1.48× | 2.07× | 2.51× |

(`*` = mở rộng ngoài spec. Bảng sinh tự động bằng `scripts/make_table.py`, xem `bench/results/comparison.md`.)

- Thời gian của V0 gần như trùng giữa hai máy (85.6 và 86.1 ms ở 1M), xác nhận rằng CPU là như nhau. Toàn bộ khác biệt nằm ở H2D: 179 ms trên x4 so với 33.4 ms trên x16 cho 512 MB.
- Trên máy x16, V1 và V2 theo spec đều **nhanh hơn CPU** ở 100k và 1M: V1 đạt 1.32–1.38×, V2 đạt 1.46–1.56×. V2 nhanh hơn V1 vì top-k trên GPU (0.31 ms) nhanh hơn top-k trên CPU (9.0 ms), và V2 chỉ D2H k kết quả thay vì N distances. Ở 10k thì V1 ≈ V2, vì top-k trên 10k phần tử chỉ mất 0.02 ms.
- Workload 10k vẫn thua CPU ở mọi bản GPU, vì chi phí cố định mỗi lần gọi đã lớn hơn 0.14 ms.
- V1-opt và V2-opt là phần mở rộng (xem `report/gpu_section.md` §9), đạt lần lượt 1.75–2.16× và 2.28–2.79× ở N ≥ 100k. Thứ tự V1-opt < V2-opt giữ nguyên như V1 < V2, nên kết luận "chọn top-k trên GPU có lợi" vẫn đúng sau khi đã tối ưu phần truyền dữ liệu. Speedup chính thức theo spec vẫn là cột **V2**.
- Biểu đồ: `bench/results/pcie_x16/fig_latency.png`, `fig_speedup.png`, `fig_breakdown_v2.png`.
