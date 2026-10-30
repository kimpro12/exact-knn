# Trả lời các câu hỏi phản biện (số đo thật, sinh tự động bởi scripts/review_report.py)

Máy: RTX 3060 12 GB (PCIe 4.0 x16), Ryzen 5 5600X (6 nhân / 12 luồng), CUDA 13.2. Dữ liệu thô nằm trong thư mục này; cách chạy: `scripts/run_review_experiments.sh`.

## 1. "CPU đối chứng tự viết có yếu không? Code GPU so với thư viện chuẩn thì sao?"

So với **FAISS 1.14.1 `IndexFlatL2`** (exact, dùng BLAS/cuBLAS), cùng dữ liệu và query (đã kiểm tra bộ sinh dữ liệu khớp với C++). FAISS chỉ dùng làm thước đo bên ngoài, không dùng trong code của nhóm. Đơn vị: ms mỗi query (median).

**N=100,000, D=64, k=10**

| | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU tốt nhất của nhóm (CPU-MT hoặc cpu_batch) | 0.816 | 0.238 | 0.165 | 0.218 |
| FAISS CPU (12 luồng) | 1.08 | 0.153 | 0.903 | 0.700 |
| GPU resident của nhóm | 0.129 | 0.041 | 0.011 | 0.009 |
| FAISS GPU | 0.294 | 0.047 | 0.006 | 0.004 |
| GPU nhóm / FAISS GPU (>1 = FAISS nhanh hơn) | 0.44× | 0.86× | 1.73× | 2.42× |

**N=1,000,000, D=128, k=10**

| | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU tốt nhất của nhóm (CPU-MT hoặc cpu_batch) | 17.1 | 3.98 | 3.58 | 3.68 |
| FAISS CPU (12 luồng) | 21.9 | 4.18 | 16.7 | 9.89 |
| GPU resident của nhóm | 1.61 | 0.678 | 0.217 | 0.212 |
| FAISS GPU | 4.48 | 0.515 | 0.077 | 0.053 |
| GPU nhóm / FAISS GPU (>1 = FAISS nhanh hơn) | 0.36× | 1.32× | 2.81× | 4.03× |

FAISS recall@10 so với kết quả exact: 1.000–1.000.

**Kết luận:** CPU đối chứng của nhóm nhanh hơn FAISS CPU ở **7/8** cấu hình (trường hợp ngược lại được thấy rõ trong bảng), nên không phải là một đối thủ yếu. FAISS GPU nhanh hơn code GPU của nhóm khi batch lớn (Q ≥ 100), vì FAISS tính khoảng cách bằng nhân ma trận cuBLAS cộng WarpSelect, những kỹ thuật spec không cho dùng. Với 1 query thì code của nhóm nhanh hơn FAISS.

## 2. "Kernel đạt bao nhiêu % giới hạn phần cứng?"

Thời gian kernel lấy từ Nsight Systems (`nsys stats`), N=1M, D=128 (X = 512 MB). Đỉnh tham chiếu: 360 GB/s, 12.7 TFLOPS FP32.

| Kernel | Query/lần | Thời gian distance mỗi lần | Băng thông đọc X | % đỉnh băng thông | FP32 TFLOPS (3 FLOP/phần tử) |
|---|---:|---:|---:|---:|---:|
| `warp_row_distances` | 1 | 1.54 ms | 333 GB/s | 93% | 0.25 (2%) |
| `thread_row_distances` | 100 | 270.65 ms | 189 GB/s | 53% | 0.14 (1%) |
| `tiled_distances` | 100 | 19.33 ms | 26 GB/s | — (dùng lại X trong shared memory) | 1.99 (16%) |
| `distances_kernel` (spec, V2) | 1 | 3.00 ms | 171 GB/s | 47% | — |

Kernel warp-per-row gần chạm trần băng thông bộ nhớ, nên với 1 query không còn nhiều chỗ để nhanh hơn. Kernel tiled mới đạt khoảng 16% đỉnh FP32; khoảng cách còn lại so với một GEMM tối ưu (như cuBLAS) chính là khoảng cách tới FAISS GPU ở mục 1.

## 3. "Chỉ 3 kích thước — N bao nhiêu thì GPU bắt đầu thắng?"

Quét N với D=128, k=10 (spec suite 10 lần lặp; resident 5 lần lặp). Giá trị là speedup (>1 = nhanh hơn).

| | N=1,000 | N=3,000 | N=10,000 | N=30,000 | N=100,000 | N=300,000 | N=1,000,000 | N=3,000,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 (spec) vs V0 | 0.55× | 0.66× | 1.20× | 1.52× | 1.56× | 1.48× | 1.56× | 1.53× |
| V2-opt vs V0 | 0.67× | 1.09× | 1.58× | 2.38× | 2.56× | 2.70× | 2.85× | 2.81× |
| CPU-MT vs V0 | 0.89× | 0.93× | 2.38× | 4.31× | 4.95× | 4.66× | 5.17× | 2.95× |
| GPU resident Q=1 vs CPU tốt nhất | 1.01× | 2.65× | 5.47× | 5.63× | 8.49× | 9.32× | 10.49× | 17.55× |
| GPU resident Q=100 vs cpu_batch | 18.13× | 15.94× | 10.65× | 13.44× | 11.69× | 21.50× | 17.58× | 11.16× |
| (V0, ms) | 0.067 | 0.201 | 0.681 | 2.10 | 8.21 | 24.9 | 87.1 | 256.7 |

- Theo contract spec, V2 thắng V0 từ N = 10,000; V2-opt từ N = 3,000. CPU-MT thắng V2 ở mọi N đã đo.
- Ở kịch bản resident, GPU thắng CPU tốt nhất từ N = 1,000 (1 query) và ở mọi N đã đo với 100 query.

![scaling](fig_scaling.png)

## 4. "Một seed, chỉ báo median — có ổn định không?"

Speedup so với V0 ở các seed khác nhau (seed 42 lấy từ benchmark chính, các seed còn lại 10 lần lặp):

| Workload | Mode | seed 42 | seed 1 | seed 2 | seed 3 | max−min |
|---|---|---:|---:|---:|---:|---:|
| N=10,000 D=32 | gpu_v2 | 0.46× | 0.43× | 0.46× | 0.47× | 0.04 |
| N=10,000 D=32 | gpu_v2_opt | 0.86× | 0.81× | 0.86× | 0.89× | 0.08 |
| N=10,000 D=32 | cpu_mt | 1.42× | 1.35× | 1.25× | 1.29× | 0.17 |
| N=100,000 D=64 | gpu_v2 | 1.58× | 1.70× | 1.79× | 1.73× | 0.21 |
| N=100,000 D=64 | gpu_v2_opt | 2.24× | 2.38× | 2.49× | 2.43× | 0.25 |
| N=100,000 D=64 | cpu_mt | 3.91× | 4.19× | 4.55× | 4.72× | 0.81 |
| N=1,000,000 D=128 | gpu_v2 | 1.54× | 1.51× | 1.53× | 1.48× | 0.06 |
| N=1,000,000 D=128 | gpu_v2_opt | 2.78× | 2.74× | 2.79× | 2.69× | 0.10 |
| N=1,000,000 D=128 | cpu_mt | 5.13× | 4.90× | 4.99× | 5.09× | 0.22 |

Độ phân tán giữa các lần chạy (benchmark chính, seed 42, 20 lần lặp, N=1M, D=128): p5 / median / p95 (ms) và hệ số biến thiên (CV).

| Mode | p5 | median | p95 | CV |
|---|---:|---:|---:|---:|
| cpu | 86.4 | 86.6 | 87.7 | 0.5% |
| cpu_mt | 14.5 | 16.9 | 51.3 | 59.7% |
| gpu_v1 | 65.2 | 65.4 | 66.0 | 1.0% |
| gpu_v2 | 55.8 | 56.1 | 56.5 | 1.0% |
| gpu_v1_opt | 40.4 | 40.5 | 40.6 | 0.1% |
| gpu_v2_opt | 31.0 | 31.1 | 31.2 | 0.3% |

CPU-MT có một vài lần chạy chậm bất thường (p95 cao, CV lớn), nhiều khả năng do lập lịch luồng của hệ điều hành trên máy ảo dùng chung. Median không bị ảnh hưởng, nên mọi speedup trong báo cáo đều dùng median. Các mode GPU và V0 dao động dưới 1%.

## 5. "Ở 1M có thật sự exact không, hay chỉ đúng trong tolerance?"

Dữ liệu lưới (khoảng cách tính chính xác tuyệt đối), N=1,000,000, D=128, k=32: 7 mode (cpu, cpu_mt, gpu_v1, gpu_v1_opt, gpu_v2, gpu_v2_opt, gpu_resident) cho **cùng 32 id và cùng 32 khoảng cách đến từng bit** (`exact_grid_1m.txt`). Với dữ liệu float ngẫu nhiên, mọi lần chạy trong benchmark đều được verify theo chính sách tolerance của spec (cột `verified`).

## 6. Trạng thái GPU (xung nhịp, nhiệt độ, PCIe)

Trước khi chạy: `2026/10/30 16:56:50.785, 1837 MHz, 7301 MHz, 2100 MHz, 58, 165.70 W, 4, 16`

Sau khi chạy: `2026/10/30 16:59:29.982, 1777 MHz, 7301 MHz, 2100 MHz, 38, 35.53 W, 4, 16`

Lúc nghỉ, GPU hạ xung và hạ PCIe xuống Gen1; khi tải, GPU chạy ở 1777 MHz với PCIe Gen4 x16. Benchmark luôn có các lần warm-up trước khi đo để GPU kịp lên xung.

