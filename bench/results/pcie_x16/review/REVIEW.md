# Trả lời các câu hỏi phản biện (số đo thật, sinh tự động bởi scripts/review_report.py)

Máy: RTX 3060 12 GB (PCIe 4.0 x16), Ryzen 5 5600X (6 nhân / 12 luồng), CUDA 13.2. Dữ liệu thô nằm trong thư mục này; cách chạy: `scripts/run_review_experiments.sh`.

## 1. "CPU đối chứng tự viết có yếu không? Code GPU so với thư viện chuẩn thì sao?"

So với **FAISS 1.14.1 `IndexFlatL2`** (exact, dùng BLAS/cuBLAS), cùng dữ liệu và query (đã kiểm tra bộ sinh dữ liệu khớp với C++). FAISS chỉ dùng làm thước đo bên ngoài, không dùng trong code của nhóm. Đơn vị: ms mỗi query (median).

**N=100,000, D=64, k=10**

| | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU tốt nhất của nhóm (CPU-MT hoặc cpu_batch) | 0.789 | 0.224 | 0.167 | 0.215 |
| FAISS CPU (12 luồng) | 0.973 | 0.146 | 0.904 | 0.700 |
| GPU resident của nhóm | 0.129 | 0.041 | 0.011 | 0.009 |
| FAISS GPU | 0.293 | 0.046 | 0.006 | 0.004 |
| GPU nhóm / FAISS GPU (>1 = FAISS nhanh hơn) | 0.44× | 0.88× | 1.72× | 2.41× |

**N=1,000,000, D=128, k=10**

| | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU tốt nhất của nhóm (CPU-MT hoặc cpu_batch) | 15.3 | 4.14 | 3.51 | 3.51 |
| FAISS CPU (12 luồng) | 22.3 | 8.01 | 16.1 | 9.80 |
| GPU resident của nhóm | 1.61 | 0.681 | 0.216 | 0.212 |
| FAISS GPU | 4.46 | 0.514 | 0.077 | 0.053 |
| GPU nhóm / FAISS GPU (>1 = FAISS nhanh hơn) | 0.36× | 1.33× | 2.80× | 4.04× |

FAISS recall@10 so với kết quả exact: 1.000–1.000.

**Kết luận:** CPU đối chứng của nhóm nhanh hơn FAISS CPU ở **7/8** cấu hình (trường hợp ngược lại được thấy rõ trong bảng), nên không phải là một đối thủ yếu. FAISS GPU nhanh hơn code GPU của nhóm khi batch lớn (Q ≥ 100), vì FAISS tính khoảng cách bằng nhân ma trận cuBLAS cộng WarpSelect, những kỹ thuật spec không cho dùng. Với 1 query thì code của nhóm nhanh hơn FAISS.

## 2. "Kernel đạt bao nhiêu % giới hạn phần cứng?"

Thời gian kernel lấy từ Nsight Systems (`nsys stats`), N=1M, D=128 (X = 512 MB). Đỉnh tham chiếu: 360 GB/s, 12.7 TFLOPS FP32.

| Kernel | Query/lần | Thời gian distance mỗi lần | Băng thông đọc X | % đỉnh băng thông | FP32 TFLOPS (3 FLOP/phần tử) |
|---|---:|---:|---:|---:|---:|
| `warp_row_distances` | 1 | 1.53 ms | 334 GB/s | 93% | 0.25 (2%) |
| `thread_row_distances` | 100 | 270.40 ms | 189 GB/s | 53% | 0.14 (1%) |
| `tiled_distances` | 100 | 19.33 ms | 26 GB/s | — (dùng lại X trong shared memory) | 1.99 (16%) |
| `distances_kernel` (spec, V2) | 1 | 3.00 ms | 171 GB/s | 47% | — |

Kernel warp-per-row gần chạm trần băng thông bộ nhớ, nên với 1 query không còn nhiều chỗ để nhanh hơn. Kernel tiled mới đạt khoảng 16% đỉnh FP32; khoảng cách còn lại so với một GEMM tối ưu (như cuBLAS) chính là khoảng cách tới FAISS GPU ở mục 1.

## 3. "Chỉ 3 kích thước — N bao nhiêu thì GPU bắt đầu thắng?"

Quét N với D=128, k=10 (spec suite 10 lần lặp; resident 5 lần lặp). Giá trị là speedup (>1 = nhanh hơn).

| | N=1,000 | N=3,000 | N=10,000 | N=30,000 | N=100,000 | N=300,000 | N=1,000,000 | N=3,000,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V2 (spec) vs V0 | 0.56× | 0.64× | 1.21× | 1.52× | 1.58× | 1.49× | 1.56× | 1.53× |
| V2-opt vs V0 | 0.68× | 1.11× | 1.58× | 2.36× | 2.60× | 2.66× | 2.85× | 2.79× |
| CPU-MT vs V0 | 0.88× | 0.93× | 2.40× | 4.32× | 4.79× | 4.62× | 5.05× | 2.81× |
| GPU resident Q=1 vs CPU tốt nhất | 1.05× | 2.71× | 5.47× | 5.68× | 8.66× | 10.64× | 11.19× | 18.31× |
| GPU resident Q=100 vs cpu_batch | 17.00× | 15.45× | 10.45× | 11.33× | 11.69× | 21.89× | 15.47× | 11.09× |
| (V0, ms) | 0.067 | 0.201 | 0.683 | 2.10 | 8.28 | 24.7 | 87.4 | 256.3 |

- Theo contract spec, V2 thắng V0 từ N = 10,000; V2-opt từ N = 3,000. CPU-MT thắng V2 ở mọi N đã đo.
- Ở kịch bản resident, GPU thắng CPU tốt nhất từ N = 1,000 (1 query) và ở mọi N đã đo với 100 query.

![scaling](fig_scaling.png)

## 4. "Một seed, chỉ báo median — có ổn định không?"

Speedup so với V0 ở các seed khác nhau (seed 42 lấy từ benchmark chính, các seed còn lại 10 lần lặp):

| Workload | Mode | seed 42 | seed 1 | seed 2 | seed 3 | max−min |
|---|---|---:|---:|---:|---:|---:|
| N=10,000 D=32 | gpu_v2 | 0.51× | 0.44× | 0.46× | 0.47× | 0.07 |
| N=10,000 D=32 | gpu_v2_opt | 0.96× | 0.83× | 0.87× | 0.89× | 0.13 |
| N=10,000 D=32 | cpu_mt | 1.62× | 0.98× | 1.10× | 1.19× | 0.64 |
| N=100,000 D=64 | gpu_v2 | 1.74× | 1.72× | 1.79× | 1.78× | 0.07 |
| N=100,000 D=64 | gpu_v2_opt | 2.42× | 2.40× | 2.54× | 2.49× | 0.14 |
| N=100,000 D=64 | cpu_mt | 4.23× | 4.05× | 4.31× | 4.25× | 0.26 |
| N=1,000,000 D=128 | gpu_v2 | 1.59× | 1.52× | 1.55× | 1.47× | 0.13 |
| N=1,000,000 D=128 | gpu_v2_opt | 2.89× | 2.76× | 2.82× | 2.64× | 0.25 |
| N=1,000,000 D=128 | cpu_mt | 5.25× | 4.90× | 5.05× | 4.74× | 0.51 |

Độ phân tán giữa các lần chạy (benchmark chính, seed 42, 20 lần lặp, N=1M, D=128): p5 / median / p95 (ms) và hệ số biến thiên (CV).

| Mode | p5 | median | p95 | CV |
|---|---:|---:|---:|---:|
| cpu | 87.9 | 88.5 | 89.1 | 0.7% |
| cpu_mt | 16.1 | 16.8 | 47.8 | 52.9% |
| gpu_v1 | 65.1 | 65.3 | 65.5 | 0.2% |
| gpu_v2 | 55.3 | 55.5 | 55.7 | 0.2% |
| gpu_v1_opt | 39.9 | 40.0 | 40.0 | 0.1% |
| gpu_v2_opt | 30.5 | 30.6 | 30.7 | 0.2% |

CPU-MT có một vài lần chạy chậm bất thường (p95 cao, CV lớn), nhiều khả năng do lập lịch luồng của hệ điều hành trên máy ảo dùng chung. Median không bị ảnh hưởng, nên mọi speedup trong báo cáo đều dùng median. Các mode GPU và V0 dao động dưới 1%.

## 5. "Ở 1M có thật sự exact không, hay chỉ đúng trong tolerance?"

Dữ liệu lưới (khoảng cách tính chính xác tuyệt đối), N=1,000,000, D=128, k=32: 7 mode (cpu, cpu_mt, gpu_v1, gpu_v1_opt, gpu_v2, gpu_v2_opt, gpu_resident) cho **cùng 32 id và cùng 32 khoảng cách đến từng bit** (`exact_grid_1m.txt`). Với dữ liệu float ngẫu nhiên, mọi lần chạy trong benchmark đều được verify theo chính sách tolerance của spec (cột `verified`).

## 6. Trạng thái GPU (xung nhịp, nhiệt độ, PCIe)

Trước khi chạy: `2026/10/30 16:45:12.603, 210 MHz, 405 MHz, 2100 MHz, 28, 11.66 W, 1, 16`

Sau khi chạy: `2026/10/30 16:48:02.511, 1777 MHz, 7301 MHz, 2100 MHz, 36, 35.86 W, 4, 16`

Lúc nghỉ, GPU hạ xung và hạ PCIe xuống Gen1; khi tải, GPU chạy ở 1777 MHz với PCIe Gen4 x16. Benchmark luôn có các lần warm-up trước khi đo để GPU kịp lên xung.

