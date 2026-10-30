# MASTER SPEC v2.0 — GPU-Accelerated Exact kNN (CUDA)

> Trạng thái: **CONTRACT FROZEN FOR IMPLEMENTATION**. Hai Claude Code phải đọc file này trước spec riêng. Nếu muốn đổi interface, mở PR thay đổi contract và hai owner cùng duyệt.
>
> Nguồn: `Ke_hoach_BTL_GPU_Exact_kNN_CUDA(2).pdf` (kế hoạch 23/10/2026). Những điểm cần làm rõ hơn đề cương được đánh dấu **[QUYẾT ĐỊNH]**.

## 0. Mục tiêu và ranh giới

Triển khai **một truy vấn kNN exact** trên N vector D chiều bằng bình phương khoảng cách Euclid; so sánh ba phiên bản:

- **V0:** CPU tính khoảng cách + CPU Top-k.
- **V1:** GPU tính toàn bộ N khoảng cách; copy toàn bộ distances về CPU; CPU chọn Top-k.
- **V2:** GPU tính khoảng cách + GPU hierarchical Top-k; CPU chỉ nhận **k cặp kết quả cuối**. Không đưa N khoảng cách hoặc danh sách ứng viên trung gian về CPU để chọn.

Không yêu cầu: approximate search, FAISS/Thrust/CUB làm thay selection, WarpSelect đầy đủ, đa GPU, multiquery, Tensor Core, autotuning, kernel fusion, profiling Nsight sâu, nghiên cứu mới.

Mục tiêu nghiệm thu: đúng, tái lập được, đo công bằng; **không bắt buộc GPU nhanh hơn CPU**.

## 1. Dữ liệu và quy ước chính thức

- `X`: mảng **float32 row-major** liên tục, độ dài đúng `N*D`; phần tử `X[i*D+j]`.
- `q`: float32 liên tục, độ dài `D`.
- `N >= 1`, `D >= 1`; chỉ một query mỗi lần gọi.
- `distance2(i) = sum_{j=0}^{D-1} (X[i*D+j] - q[j])^2` (float32); **không lấy căn**.
- `Neighbor { float distance2; int id; }` với ID gốc `i` thuộc `[0,N)`.
- Thứ tự toàn phần cho dữ liệu hợp lệ: `(distance2 tăng dần, id tăng dần)`. **Không dùng epsilon trong comparator** vì phá quan hệ thứ tự chặt. Nếu bằng đúng số thực float, so ID.
- Chỉ nhận tọa độ **finite**. [QUYẾT ĐỊNH] Bài test và benchmark dùng giá trị trong `[-1,1]`, bảo đảm các bình phương không overflow float32 trong quy mô thực nghiệm. Không tuyên bố hỗ trợ mọi giá trị finite rất lớn có thể tạo `INF`.
- Seed mặc định = `42`; phát sinh dữ liệu deterministically; cùng bộ input được dùng cho V0/V1/V2.
- **[QUYẾT ĐỊNH] Miền k:** V0 cho phép `1 <= k <= N`. V1 và V2 phiên bản nộp hỗ trợ `1 <= k <= min(N, 32)`; như vậy test `N=20,k=N=20` hợp lệ cho cả ba. Các k benchmark chính: `1,5,10,16`, mặc định `10`. Không được lặng lẽ trả kết quả sai/giảm k khi k lớn hơn 32: phải báo lỗi rõ ràng. Không tuyên bố GPU hỗ trợ `k=N` đối với N>32.
- `N*D` và chỉ số truy cập phải được kiểm tra tránh overflow (đặc biệt cast sang `size_t` trước phép nhân); `id` dùng `int`, nên N không vượt miền `int`.
- Input vi phạm hợp đồng -> `std::invalid_argument` hoặc `std::overflow_error` với mô tả; lỗi CUDA -> `std::runtime_error` có tên API lỗi. Không chấp nhận UB/crash/silent result.

## 2. API duy nhất — `include/knn_api.hpp`

Không ai được tự tạo public API khác. Có thể thêm internal helpers trong file riêng.

```cpp
#pragma once
#include <vector>

namespace knn {
struct Neighbor { float distance2; int id; };
struct GpuTimings {
    double h2d_ms = 0.0;
    double distance_ms = 0.0;
    double topk_ms = 0.0;
    double d2h_ms = 0.0;
};

// B: CPU implementation and CPU selection
std::vector<Neighbor> select_topk_cpu(const std::vector<float>& distances, int k);
std::vector<Neighbor> knn_cpu(const std::vector<float>& X,
                              const std::vector<float>& q, int N, int D, int k);

// A: CUDA distance (returns ALL N distances to host; intentional for V1)
std::vector<float> gpu_compute_distances(const std::vector<float>& X,
                                         const std::vector<float>& q,
                                         int N, int D,
                                         GpuTimings* timings = nullptr);

// B: V1 orchestration = A's GPU distance + B's select_topk_cpu
std::vector<Neighbor> knn_gpu_v1(const std::vector<float>& X,
                                 const std::vector<float>& q,
                                 int N, int D, int k,
                                 GpuTimings* timings = nullptr);

// A: V2 full GPU distance + hierarchical Top-k
std::vector<Neighbor> knn_gpu_v2(const std::vector<float>& X,
                                 const std::vector<float>& q,
                                 int N, int D, int k,
                                 GpuTimings* timings = nullptr);
} // namespace knn
```

**QUAN TRỌNG:** File header thực tế được cung cấp kèm bộ tài liệu tại `include/knn_api.hpp`. Default argument `= nullptr` chỉ xuất hiện trong khai báo header; khi định nghĩa hàm trong `.cpp/.cu` không lặp lại default argument.

**Ownership:** A owns `gpu_compute_distances()` and `knn_gpu_v2()`. B owns `knn_cpu()`, `select_topk_cpu()`, `knn_gpu_v1()`; wrapper V1 **gọi hàm GPU do A cung cấp**, B không viết CUDA kernel. `GpuTimings` do A điền cho các giai đoạn có thật; `topk_ms=0` trong V1 vì Top-k chạy CPU (B đo CPU topk riêng khi cần).

**Đo end-to-end**: B dùng `std::chrono::steady_clock` đo **từ trước lúc gọi API đến sau khi API trả kết quả trên CPU**, bao gồm allocation/memcpy/CPU selection/sync. `GpuTimings` đo thành phần GPU bằng CUDA events và không thay thế end-to-end. B không được cộng vài GPU events rồi gắn nhãn end-to-end.

## 3. Thuật toán V0/V1/V2

### V0 (B)

1. Validate X/q/N/D/k.
2. Tính N distances trên CPU theo `float`.
3. Chọn Top-k dùng comparator `(distance2,id)` và `std::nth_element` khi `k<N`, sau đó `std::sort` phần đầu; với `k==N`, chỉ `std::sort` toàn bộ.
4. Trả đúng k `Neighbor`, không trùng ID.

### V1 (A + B)

1. A cấp phát/copy X,q H2D; launch distance CUDA; copy N `float` về CPU; giải phóng tài nguyên, kiểm lỗi, sync đúng.
2. B gọi `select_topk_cpu(distances,k)`; ID bằng chỉ số trong mảng distances.
3. V1 là baseline phân tách giai đoạn tính distance. Không được giới thiệu V1 là full-GPU kNN.

### V2 (A)

1. Tính N distances trên GPU, giữ cặp `(distance2, original_id)` logic trên device.
2. Với `B=256`, mỗi block lấy tối đa B candidate; shared memory và đồng bộ trong block; thực hiện **k lần parallel argmin**, mỗi lần ghi winner `(distance2,id)` và đánh dấu vị trí thắng thành sentinel `(INF,INT_MAX)`.
3. Đầu ra mỗi block đúng **k slot**; block cuối thiếu candidate sẽ pad sentinel, **không đọc OOB**. Khi số hợp lệ trong block nhỏ hơn k, vài slot là sentinel, không được trả chúng trong kết quả cuối.
4. Lặp nhiều tầng GPU trên các candidates k×ceil(current_size/B) (có thể chứa sentinel), giữ ID gốc. Khi số candidates `<= B`, chạy kernel Top-k cuối chọn đúng k kết quả valid và copy **chỉ k Neighbor** về CPU. Với N<=B, dùng luôn final kernel; không cần multi-stage.
5. **Termination:** Vì k<=32 < B, mỗi tầng với n>B làm n' = ceil(n/B)*k < n, nên chắc chắn kết thúc. Nếu k>B hoặc config làm số ứng viên không giảm thì phải từ chối/không dùng.
6. Pair comparator ở mọi tầng giống CPU; sentinel luôn sau candidate hữu hạn; reduction phải track **slot thắng** riêng với ID gốc; loại winner theo slot, không xóa mọi candidate trùng ID/distance.
7. CPU chỉ dispatch/allocate/sync/copy cuối; **không thực hiện selection**.
8. Phải có error checking (`cudaGetLastError`, lỗi memcpy/alloc, sync) và cleanup RAII / exception-safe.

## 4. Correctness contract

- Dữ liệu thử xác định (khoảng cách nguyên không nhập nhằng): so **chính xác danh sách ID, thứ tự và distance** nếu có cùng float representation; nơi cần sai số, dùng tolerances `abs <= 1e-4 + 1e-4*|ref|`.
- Trên dữ liệu ngẫu nhiên, **không áp điều kiện exact ID một cách mù quáng nếu khoảng cách sát nhau** do CPU/GPU có thể khác FMA/rounding. Đối chiếu khoảng cách với tolerance; chỉ yêu cầu ID exact khi có khoảng cách ranh giới lớn hơn biên sai số và thứ tự đủ ổn định; test logic tie riêng bằng dữ liệu integer distance.
- Test bắt buộc: `N=5,D=2,k=2` kiểm bằng tay; `N=1,D=1,k=1`; `N=20,k=20`; `N=10000,k=1`; all zeros; duplicates; equal distances sorted by ID; `N=257,1003,B=256`; seeded random N=10k/100k; k=5/10/16; invalid k=0/k>N/k>32 trên GPU; invalid shape; NaN/Inf (từ chối).
- **Nguồn oracle:** B viết CPU baseline + một bộ fixtures nhỏ có kết quả tự tính hoặc hardcoded độc lập. Không lấy chính output GPU làm expected.
- **[QUYẾT ĐỊNH] CMake phải hỗ trợ `-DKNN_ENABLE_CUDA=OFF`: configure C++-only để build/run CPU baseline + CPU tests khi chưa có CUDA toolkit. Với `KNN_ENABLE_CUDA=ON`, build đầy đủ các `.cu`, GPU APIs và tests trên máy hỗ trợ NVIDIA.**
- Unit tests CPU chạy kể cả chưa có GPU. Test GPU khi có CUDA device và binary GPU; nếu không có GPU, ghi `SKIP` rõ, tuyệt đối không `PASS` giả.
- Kết quả verification phải báo PASS/FAIL, case, seed, N,D,k và sai lệch khi FAIL.

## 5. Benchmark contract

- Workloads: `(N,D,k) = (10000,32,10), (100000,64,10), (1000000,128,10)`; optional cố định `N=100000,D=128`, k={1,5,10,16}.
- Cùng input và máy; chạy warm-up; 10-30 repeats (default 20); báo median; dành đủ memory và ghi GPU model, CUDA toolkit, compiler, driver, CPU và OS.
- T_CPU = end-to-end V0 trong CPU memory. T_V1 = end-to-end GPU distance + D2H N distances + CPU Top-k. T_V2 = end-to-end H2D + GPU distance + GPU Top-k + D2H k results (cộng allocation & host overhead). **Speedup = median(T_CPU) / median(T_V2)**.
- CUDA events cho `h2d_ms`, `distance_ms`, `topk_ms`, `d2h_ms` ở **cùng stream** và sync đúng; ghi đây là component timing. Không suy ra speedup chỉ từ compute-only. In thành phần của V2 để giải thích bottleneck.
- CSV tối thiểu: `mode,N,D,k,seed,repeat,run_index,end_to_end_ms,h2d_ms,distance_ms,topk_ms,d2h_ms,verified,gpu_name,notes`; dùng một hàng mỗi lần chạy hoặc aggregated rõ nhãn; không bịa số đo.
- Plot: end-to-end time và end-to-end speedup; có thể thêm breakdown V2. Nếu GPU chậm hơn, phân tích đúng thay vì thay đổi cách đo.

## 6. Repo / file ownership

```
gpu-exact-knn/
  specs/MASTER_SPEC.md                 (frozen / 2 owners approve)
  specs/GPU_SPEC.md                    (A)
  specs/CPU_EVAL_SPEC.md               (B)
  specs/INTEGRATION_SPEC.md            (shared)
  include/knn_api.hpp                 (shared / frozen)
  src/cpu_knn.cpp                      (B)
  src/gpu_v1_wrapper.cpp               (B)
  src/cuda_distances.cu                (A)
  src/cuda_topk.cu                     (A)
  src/main.cpp                         (B)
  tests/test_correctness.cpp           (B)
  bench/benchmark.cpp                  (B)
  scripts/plot.py                      (B)
  CMakeLists.txt                       (B; only contract-approved changes)
  README.md                            (B)
  report/gpu_section.md                (A)
  report/cpu_eval_section.md           (B)
  slides/                              (A CUDA slides, B remaining)
```

File `.cu` do A sở hữu; B không sửa kernel. File `.cpp`/test/bench do B sở hữu; A không sửa. Vấn đề ở contract/build -> PR có review cả hai, không tự ý rewrite code đối phương. B có thể mock GPU functions **chỉ trong test/development target**, tuyệt đối không được đưa mock vào binary benchmark chính.

## 7. Giao diện dòng lệnh chung

Executable: `knn_bench` (hoặc `knn_demo`; thống nhất tên cuối là **`knn_bench`**):

```
./knn_bench --mode cpu --N 100000 --D 64 --k 10 --seed 42
./knn_bench --mode gpu_v1 --N 100000 --D 64 --k 10 --seed 42
./knn_bench --mode gpu_v2 --N 100000 --D 64 --k 10 --seed 42
./knn_bench --verify --seed 42
./knn_bench --suite --repeat 20 --output bench/results.csv
```

CLI `--mode` đơn lẻ chạy 1 cấu hình và in top k ID, dist2, elapsed; `--verify` chạy correctness suite; `--suite` benchmark 3 workloads. Không in PASS nếu chưa thực sự chạy GPU. Có thể cung cấp `ctest` riêng.

## 8. Acceptance gates

- **G0 contract:** header commit chung, cả hai agent compile against header.
- **G1 CPU:** V0 + CPU Top-k pass fixtures, invalid inputs, k=N.
- **G2 CUDA distance:** GPU distances đúng tolerance trên N lệch block, latency component có số đo thực.
- **G3 local Top-k:** min reduction và k lần reduction pass ties, sentinel, N<256/N=257.
- **G4 V2:** GPU V2 có cùng Top-k theo quy ước trên deterministic fixtures, không copy N distances ra CPU.
- **G5 integration:** build clean `cmake`, test CPU/GPU, chạy CLI cho 3 modes, không duplicate symbol và không stub trong release.
- **G6 benchmark & handoff:** CSV raw, plot, hệ thống máy, README, bằng chứng PASS/FAIL, giải thích performance, báo cáo.

## 9. Quản lý thay đổi và sử dụng AI agent

- Không cho agent sửa file ngoài vùng ownership nếu không có PR/request.
- Agent có thể tự code nhưng **owner phải tự review thuật toán, đọc test, chạy thực nghiệm, giải thích được các quyết định thiết kế**.
- Không tự sửa mục tiêu khi benchmark xấu; không tự thêm FAISS/Thrust Top-k; không giả lập GPU và không tạo số liệu khống.
- Mỗi PR phải có: files changed, build command, tests run/results, limitations, sample output, các thay đổi contract (nếu có).
- Nếu hai agent cần chỉnh signature, **dừng merge**, đề xuất diff trên `knn_api.hpp`, nhận đồng thuận hai owner rồi mới cập nhật.
