# Phần GPU (V1 distance và V2 full GPU)

Mọi số liệu dưới đây lấy từ lần chạy thật trên **NVIDIA GeForce RTX 3060** (CC 8.6, 28 SM, 12 GB), driver 595.99.02, CUDA 13.2, PCIe x4 (theo `nvidia-smi`). Dữ liệu thô ở `bench/results.csv`.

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

## 6. Số liệu thành phần (CUDA events, median 20 lần)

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
- **Ngoài phạm vi spec, nhưng là hướng cải thiện:** dùng pinned memory, giữ X thường trú trên GPU cho nhiều query, batch nhiều query, kernel distance có truy cập coalesced (tiling bằng shared memory), hoặc dùng máy có PCIe x16.

Không tuyên bố đã cài đặt WarpSelect, và không lấy thời gian kernel đơn lẻ để kết luận về hiệu năng toàn pipeline.
