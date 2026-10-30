# GPU SPEC v2.0 — Người A / CUDA owner

> Đọc `MASTER_SPEC.md` trước. Đây là **spec triển khai** cho Claude Code của người A; không sửa file người B. Mục tiêu là **full GPU V2 exact Top-k**, không phải WarpSelect.

## A. Phạm vi và deliverables

**File chính:** `src/cuda_distances.cu`, `src/cuda_topk.cu`, `report/gpu_section.md`, các slide lý thuyết CUDA thuộc A. Chỉ tạo internal headers nếu cần; không tự ý đổi `include/knn_api.hpp`.

**Exports bắt buộc** (đúng signature MASTER; mặc định `= nullptr` chỉ viết trong header, không lặp ở function definition):

1. `knn::gpu_compute_distances(X,q,N,D,timings)` — host wrapper CUDA tính N distances, trả `vector<float>` trên CPU cho V1.
2. `knn::knn_gpu_v2(X,q,N,D,k,timings)` — GPU distance + hierarchical GPU Top-k, trả duy nhất k `Neighbor`.

B phụ trách `knn_gpu_v1()` wrapper, `select_topk_cpu()`, baseline, benchmark. A không tự viết hoặc overwrite các hàm này.

## B. Thiết kế CUDA bắt buộc

### B1. GPU distance

- 1 thread xử lý 1 data vector, `i = blockIdx.x*blockDim.x + threadIdx.x`; guard `i<N`.
- `dist2 = sum_j (X[i*D+j]-q[j])^2`, lưu vào device distances[i]; chỉ đọc row-major float32.
- Chọn block size = 256 ban đầu. Không tối ưu hóa phức tạp trước correctness.
- Chỉ dùng dữ liệu finite; validate host-side. Đảm bảo size/index multiplication bằng `size_t` khi cần.
- Ghi thời gian H2D, distance kernel, D2H vào `GpuTimings` nếu pointer != nullptr; CUDA events cùng stream, synchronize đúng; CUDA API errors phải surfaced.
- V1 cố ý D2H toàn N distances; đây không vi phạm hạn chế của V2.

### B2. Block-local argmin + Top-k

- Candidate là cặp `{float distance2; int original_id}`; nếu cần lưu thêm `slot` để loại đúng winner trong shared memory.
- Load tối đa B=256 elements vào shared memory. Missing elements padded `(INFINITY,INT_MAX)`.
- Comparator strictly `(distance2,id)` tăng dần; sentinel luôn cuối; tuyệt đối không dùng fuzzy comparator.
- Parallel reduction mỗi vòng phải duy trì cặp `(distance,original_id,slot)` để biết slot thắng; `__syncthreads()` phải được tất cả thread trong block đi qua cùng số lần.
- Repeat `r=0..k-1`: reduce argmin, thread 0 write winner to `out[blockIdx.x*k+r]`, sync; winner slot set INF; sync. Nếu một nhóm có <k items valid, tiếp tục ghi sentinel slot (trong intermediate), **không ghi sentinel vào final k output** khi overall `N>=k`.
- Cần test `equal distance different ID`, `duplicates vectors`, `last block with 1 or 2 live entries`, `all zeros`.

### B3. Hierarchical multi-stage

- Input tầng đầu: N candidates `(distance2,original_id)` từ GPU; không đưa về host.
- Nếu count > B: launch local_topk kernel; output count'=ceil(count/B)*k. Giữ nguyên ID gốc qua tầng kế. Swap device buffers / reuse allocations nếu dễ.
- Nếu count <= B: launch final Top-k kernel ra đúng k candidates, sau đó copy k pairs về CPU. Không dùng `std::sort`, `nth_element`, Thrust, CUB hoặc CPU để lọc candidates V2.
- Với k<=32, B=256, count' < count khi count>B, nên loop chắc chắn kết thúc. Assert progress trong host scheduling.
- Các sentinel ở intermediate hợp lệ. Đảm bảo final k winners đều có ID trong `[0,N)`, không trùng ID và sorted.
- Tie-break ID original, **không dùng index mới của tầng**.

## C. GPU timing và memory

- `GpuTimings.h2d_ms`: copy X,q host-to-device; `distance_ms`: kernel distance; `topk_ms`: tổng kernel selection nhiều tầng; `d2h_ms`: copy N distances ở V1 hoặc k results ở V2.
- Timing không bao gồm toàn bộ host allocation/launch overhead; B sẽ đo full API bằng `steady_clock`. Không tự gọi `h2d+distance+topk+d2h` là end-to-end.
- Ghi lại GPU name, driver/toolkit version để B đưa vào benchmark.
- Bảo đảm cấp phát thành công, giải phóng trên error path, `cudaGetLastError()` sau kernel, sync trước khi đọc kết quả. Ưu tiên wrapper/RAII đơn giản.
- Với data 1M×128 float32 ~512MB input chưa kể buffers; tránh copy thừa dữ liệu sang các mảng lớn không cần.

## D. Tests A phải tự chạy trước bàn giao

1. Distance: `N=1`, `N=5,D=2`, `N=257`, `N=1003`, `N=10000,D=32`; so CPU distances tolerance.
2. Local Top-k: B=256, k=1/5/10/16/20/32, equal distances/duplicates/partial block; riêng test k=20,N=20.
3. Hierarchical: `N=1000,10000,100000`, k=1/10/16; kiểm tra ID, thứ tự và không sentinel.
4. N=20,k=20 và N=1,k=1 pass end-to-end V2.
5. Invalid: NaN/Inf, dimensions mismatch, `k>32` GPU, zero inputs — fail rõ ràng.
6. Có fixture deterministic tự tính để test; full independent oracle của B sẽ chạy sau merge.

**Không tự tạo benchmark results giả.** Nếu thiếu GPU, chỉ compile/static review; nêu rõ chưa runtime verified.

## E. Acceptance gates của A

- G2: `gpu_compute_distances` đủ đúng, trả all N distances; test N=257.
- G3: Local Top-k k-lần min-reduction hoạt động theo tie-breaking; không đọc OOB, không deadlock.
- G4: V2 trả đúng k ID/distance, giữ original ID, không CPU Top-k và không copy N distances về CPU.
- G5: B có thể link hai API của A mà **không chỉnh** public header.
- G6: Có breakdown kernel timing thực tế, giải thích vì sao Top-k nhiều tầng có overhead.

## F. Phần báo cáo/thuyết trình A chịu trách nhiệm

- Sơ đồ V0/V1/V2, tập trung V1/V2 và luồng dữ liệu host/device.
- CUDA grid / block / thread / shared memory / synchronization; giải thích 1-thread-per-vector.
- Min-reduction, repeat k times, hierarchical candidate reduction; chứng minh mỗi block giữ Top-k là exact (bỏ ứng viên x nếu đã có ít nhất k ứng viên trước x trong chính nhóm đó).
- Tradeoffs và bottleneck (`k` tăng => thêm reductions/sync; N nhỏ => launch/copy overhead; data lớn => bandwidth).
- Slide/demo V2, bộ số liệu timing GPU do A cung cấp, không tuyên bố cài WarpSelect.

## G. Cấm agent tự làm lệch spec

- Không viết lại `src/cpu_knn.cpp`, `src/gpu_v1_wrapper.cpp`, `tests/test_correctness.cpp`, `bench/benchmark.cpp`, `CMakeLists.txt` trên branch A.
- Không thay `(distance2,id)` bằng chỉ khoảng cách; không dùng CPU chọn Top-k trong V2.
- Không tự tăng k đến >=B, không đổi data type sang double/half, không tự bổ sung approximate algorithm.
- Không đánh đồng 1 kernel nhanh hơn CPU với toàn bộ pipeline nhanh hơn.

## H. Bàn giao

PR `feature/gpu-cuda` gồm code `.cu`, README ghi compiler flags nếu cần, bằng chứng test GPU thực (GPU/model), sample V2 outputs, timings breakdown và danh sách limitation. Trong PR nêu public symbols để B liên kết và giải thích cụ thể block cuối, sentinel, argmin slot, FMA/rounding.
