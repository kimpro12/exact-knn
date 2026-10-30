# Kịch bản mở rộng: X thường trú trên GPU + batch query (số đo thật, sinh bởi scripts/resident_report.py)

Mỗi ô là **thời gian trung bình cho một query** (ms) = median(tổng thời gian trả lời Q query) / Q, end-to-end bằng steady_clock. X đã nằm sẵn ở bộ nhớ của bên xử lý (RAM cho CPU, VRAM cho `gpu_resident*`); thời gian nạp X lên GPU một lần ghi riêng. Mọi lần chạy được verify với V0 và cpu_batch. `—` = không đo (vòng lặp từng query với Q=1000 quá lâu).

- N=100,000, D=64: nạp X lên GPU một lần (`GpuIndex` build) = **1.83 ms**
- N=1,000,000, D=128: nạp X lên GPU một lần (`GpuIndex` build) = **52.4 ms**

### N=100,000, D=64, k=10

| Mode | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU-MT, 1 call per query | 0.865 | 0.990 | 0.852 | — |
| CPU batch (AVX2, all threads) | 0.816 | 0.238 | 0.165 | 0.218 |
| GPU V2-opt, X re-uploaded per query | 1.56 | 1.50 | 1.49 | — |
| GPU resident, spec thread-per-row kernel | 0.174 | 0.141 | 0.137 | 0.130 |
| GPU resident, coalesced/tiled kernel | 0.129 | 0.041 | 0.011 | 0.009 |
| **Speedup GPU resident so với CPU nhanh nhất** | **6.3×** | **5.9×** | **14.9×** | **24.0×** |
| Speedup GPU resident so với CPU batch | 6.3× | 5.9× | 14.9× | 24.0× |
| Speedup GPU resident so với CPU-MT loop | 6.7× | 24.4× | 76.7× | — |
| Kernel coalesced/tiled so với kernel thread-per-row | 1.4× | 3.5× | 12.4× | 14.3× |

Hoà vốn: mỗi query nhanh hơn CPU-MT 0.736 ms, nên thời gian nạp X (1.83 ms) được bù lại sau khoảng **2 query**.

### N=1,000,000, D=128, k=10

| Mode | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU-MT, 1 call per query | 17.1 | 23.4 | 23.9 | — |
| CPU batch (AVX2, all threads) | 29.0 | 3.98 | 3.58 | 3.68 |
| GPU V2-opt, X re-uploaded per query | 30.6 | 30.7 | 32.0 | — |
| GPU resident, spec thread-per-row kernel | 2.76 | 2.73 | 2.75 | 2.74 |
| GPU resident, coalesced/tiled kernel | 1.61 | 0.678 | 0.217 | 0.212 |
| **Speedup GPU resident so với CPU nhanh nhất** | **10.6×** | **5.9×** | **16.5×** | **17.3×** |
| Speedup GPU resident so với CPU batch | 18.0× | 5.9× | 16.5× | 17.3× |
| Speedup GPU resident so với CPU-MT loop | 10.6× | 34.5× | 109.9× | — |
| Kernel coalesced/tiled so với kernel thread-per-row | 1.7× | 4.0× | 12.6× | 12.9× |

Hoà vốn: mỗi query nhanh hơn CPU-MT 15.5 ms, nên thời gian nạp X (52.4 ms) được bù lại sau khoảng **3 query**.

