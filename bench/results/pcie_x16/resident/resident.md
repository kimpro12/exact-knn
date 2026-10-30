# Kịch bản mở rộng: X thường trú trên GPU + batch query (số đo thật, sinh bởi scripts/resident_report.py)

Mỗi ô là **thời gian trung bình cho một query** (ms) = median(tổng thời gian trả lời Q query) / Q, end-to-end bằng steady_clock. X đã nằm sẵn ở bộ nhớ của bên xử lý (RAM cho CPU, VRAM cho `gpu_resident*`); thời gian nạp X lên GPU một lần ghi riêng. Mọi lần chạy được verify với V0 và cpu_batch. `—` = không đo (vòng lặp từng query với Q=1000 quá lâu).

- N=100,000, D=64: nạp X lên GPU một lần (`GpuIndex` build) = **2.38 ms**
- N=1,000,000, D=128: nạp X lên GPU một lần (`GpuIndex` build) = **51.5 ms**

### N=100,000, D=64, k=10

| Mode | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU-MT, 1 call per query | 0.789 | 0.862 | 0.867 | — |
| CPU batch (AVX2, all threads) | 0.916 | 0.224 | 0.167 | 0.215 |
| GPU V2-opt, X re-uploaded per query | 1.77 | 1.53 | 1.56 | — |
| GPU resident, spec thread-per-row kernel | 0.176 | 0.141 | 0.137 | 0.127 |
| GPU resident, coalesced/tiled kernel | 0.129 | 0.041 | 0.011 | 0.009 |
| **Speedup GPU resident so với CPU nhanh nhất** | **6.1×** | **5.5×** | **15.1×** | **23.9×** |
| Speedup GPU resident so với CPU batch | 7.1× | 5.5× | 15.1× | 23.9× |
| Speedup GPU resident so với CPU-MT loop | 6.1× | 21.2× | 78.1× | — |
| Kernel coalesced/tiled so với kernel thread-per-row | 1.4× | 3.5× | 12.4× | 14.1× |

Hoà vốn: mỗi query nhanh hơn CPU-MT 0.660 ms, nên thời gian nạp X (2.38 ms) được bù lại sau khoảng **4 query**.

### N=1,000,000, D=128, k=10

| Mode | Q=1 | Q=10 | Q=100 | Q=1000 |
|---|---:|---:|---:|---:|
| CPU-MT, 1 call per query | 15.3 | 23.0 | 24.0 | — |
| CPU batch (AVX2, all threads) | 28.7 | 4.14 | 3.51 | 3.51 |
| GPU V2-opt, X re-uploaded per query | 32.1 | 31.2 | 32.0 | — |
| GPU resident, spec thread-per-row kernel | 2.77 | 2.73 | 2.75 | 2.74 |
| GPU resident, coalesced/tiled kernel | 1.61 | 0.681 | 0.216 | 0.212 |
| **Speedup GPU resident so với CPU nhanh nhất** | **9.6×** | **6.1×** | **16.2×** | **16.6×** |
| Speedup GPU resident so với CPU batch | 17.9× | 6.1× | 16.2× | 16.6× |
| Speedup GPU resident so với CPU-MT loop | 9.6× | 33.8× | 110.9× | — |
| Kernel coalesced/tiled so với kernel thread-per-row | 1.7× | 4.0× | 12.7× | 12.9× |

Hoà vốn: mỗi query nhanh hơn CPU-MT 13.7 ms, nên thời gian nạp X (51.5 ms) được bù lại sau khoảng **4 query**.

