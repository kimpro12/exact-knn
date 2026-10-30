# Hướng dẫn tái lập (reproduce) toàn bộ kết quả

Tài liệu này mô tả cách chạy lại **mọi con số, bảng và biểu đồ** trong repo trên một máy có GPU NVIDIA, cách đối chiếu với kết quả đã công bố, và cách xử lý các lỗi thường gặp. Toàn bộ quy trình có thể chạy bằng **một lệnh**: `bash scripts/reproduce_all.sh`. Lệnh này đã được chạy thử đầy đủ trên máy đo; kết quả lần chạy thử nằm ở `bench/results/pcie_x16_repro/` (xem mục 7).

## 1. Môi trường đã dùng để đo

| Thành phần | Máy PCIe x16 (kết quả chính) | Máy PCIe x4 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3060 12 GB, CC 8.6, 28 SM | như bên trái |
| Link PCIe | **Gen4 x16** (Gen1 lúc rảnh) | **x4** (tối đa x16 / Gen3) |
| CPU | AMD Ryzen 5 5600X, 6 nhân / 12 luồng | như bên trái |
| RAM | 32 GB | 32 GB |
| OS | Ubuntu 24.04.5 LTS, kernel 6.8 | như bên trái |
| Driver / CUDA | 595.99.02 / CUDA 13.2 (nvcc 13.2.86) | như bên trái |
| Trình biên dịch | g++ 13.3.0, CMake 3.28.3 | như bên trái |
| Công cụ thêm | compute-sanitizer, Nsight Systems 2026.1.1, Python 3.12, FAISS 1.14.1 (`faiss-gpu-cu12`) | — |
| Nơi thuê | vast.ai (container có Jupyter) | vast.ai |

Thông tin máy được ghi tự động vào `system_info.txt` và `nvidia_smi.txt` trong mỗi thư mục kết quả.

**Yếu tố ảnh hưởng mạnh nhất tới kết quả là link PCIe**, không phải loại GPU. Cùng code, cùng card, nhưng máy x4 cho V2 chậm hơn CPU (0.43×), còn máy x16 cho V2 nhanh hơn CPU (1.59×). Khi thuê máy, hãy kiểm tra:

```bash
nvidia-smi --query-gpu=name,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
```

`width.current` phải là 16 nếu muốn so khớp với kết quả chính. Lúc GPU rảnh, `gen.current` thường hiện 1; điều này bình thường vì link tự nâng lên Gen4 khi có tải.

## 2. Yêu cầu phần mềm

Bắt buộc:
- GPU NVIDIA có driver hỗ trợ CUDA ≥ 12 (đã kiểm tra với 13.2);
- CUDA Toolkit có `nvcc`;
- CMake ≥ 3.18 (≥ 3.24 để tự nhận kiến trúc GPU);
- g++ hỗ trợ C++17;
- khoảng 4 GB RAM trống và 2 GB bộ nhớ GPU trống.

Tùy chọn (script tự bỏ qua bước tương ứng nếu thiếu):
- `compute-sanitizer` (đi kèm CUDA Toolkit);
- `nsys` (Nsight Systems);
- FAISS: `pip install faiss-gpu-cu12`;
- matplotlib và pandas, để vẽ hình và sinh bảng. Bước này có thể làm trên máy khác, kể cả máy không có GPU.

## 3. Lấy mã nguồn và build

```bash
git clone https://github.com/kimpro12/exact-knn && cd exact-knn
```

```bash
cmake -S . -B build -DKNN_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
```

Kiểm tra nhanh trước khi chạy benchmark dài:

```bash
./build/knn_bench --mode gpu_v2 --N 5 --D 2 --k 2 --data grid --warmup 0
./build/knn_bench --verify | tail -1
```

Dòng cuối của `--verify` phải là `== summary: 299 PASS, 0 FAIL, 0 SKIP ==`.

Nếu máy **không có GPU**, vẫn có thể build và kiểm tra phần CPU:

```bash
cmake -S . -B build-cpu -DKNN_ENABLE_CUDA=OFF && cmake --build build-cpu -j && ./build-cpu/test_correctness | tail -1
```

Kết quả mong đợi: `89 PASS, 0 FAIL, 210 SKIP`. Các case GPU phải báo SKIP kèm lý do, không bao giờ báo PASS.

## 4. Chạy lại tất cả bằng một lệnh

```bash
bash scripts/reproduce_all.sh bench/results/my_machine
```

Trên RTX 3060 + 5600X (PCIe 4.0 x16), lần chạy thử mất **khoảng 6 phút**. Thời gian từng bước bên dưới lấy từ log của lần chạy đó. Có thể đặt `REPEAT=5` trước lệnh để chạy nhanh hơn, nhưng median sẽ kém ổn định hơn. Script lần lượt làm:

| Bước | Lệnh bên trong | File kết quả trong `OUT/` | Mất khoảng |
|---|---|---|---|
| 1. Build | `cmake ... && cmake --build` | `build/` | khoảng 1 phút nếu build từ đầu |
| 2. Mô tả máy | `knn_bench --info`, `nvidia-smi` | `system_info.txt`, `nvidia_smi.txt` | — |
| 3. Kiểm tra đúng | `knn_bench --verify` | `verify_gpu.txt` | < 1 phút |
| 4. Sanitizer | `compute-sanitizer` × 4 công cụ × mọi mode GPU (100 lần chạy) | `sanitizer.txt` | khoảng 1 phút |
| 5. Benchmark spec | `knn_bench --suite --repeat 20 --warmup 3 --vary-k` | `results.csv`, `suite_log.txt` | < 1 phút |
| 6. Thử kích thước chunk | `knn_bench --mode gpu_v2_opt --chunk-bytes ...` | `chunk_sweep_v2_opt.txt` | < 1 phút |
| 7. Timeline Nsight | `nsys profile` + `scripts/nsys_timeline.py extract` | `nsys/*.nsys-rep`, `nsys/timeline_*.csv` | < 1 phút |
| 8. Kịch bản resident | `knn_bench --suite-resident --queries 1,10,100,1000` | `resident/results_resident.csv` | khoảng 1.5 phút |
| 9. Thí nghiệm phản biện | `scripts/run_review_experiments.sh` | `review/*` | khoảng 2.5 phút |
| 10. Bảng và hình | `scripts/plot.py`, `resident_report.py`, `nsys_timeline.py plot`, `review_report.py`, `make_table.py` | `fig_*.png`, `resident/resident.md`, `review/REVIEW.md`, `bench/results/comparison.md` | — |

Script dừng ngay nếu `--verify` có FAIL. Nếu máy đo thiếu matplotlib/pandas, bước 10 bị bỏ qua. Khi đó, chép thư mục kết quả sang máy khác rồi chạy:

```bash
pip install matplotlib pandas
```

```bash
OUT=bench/results/my_machine
python3 scripts/plot.py $OUT/results.csv $OUT
python3 scripts/resident_report.py $OUT/resident/results_resident.csv $OUT/resident
python3 scripts/nsys_timeline.py plot $OUT/nsys/fig_timeline.png "V1=$OUT/nsys/timeline_gpu_v1.csv" "V2=$OUT/nsys/timeline_gpu_v2.csv" "V1-opt (ext.)=$OUT/nsys/timeline_gpu_v1_opt.csv" "V2-opt (ext.)=$OUT/nsys/timeline_gpu_v2_opt.csv"
python3 scripts/review_report.py $OUT
python3 scripts/make_table.py bench/results > bench/results/comparison.md
```

## 5. Chạy từng phần riêng lẻ

Mỗi kết quả trong báo cáo đến từ một lệnh cụ thể. Tất cả dùng `--seed 42` trừ khi ghi khác. Dữ liệu được sinh tất định bằng splitmix64 (`src/datagen.hpp`), nên cùng seed thì mọi máy nhận được X và q giống nhau đến từng bit.

| Kết quả trong báo cáo | Lệnh |
|---|---|
| Bảng V0/V1/V2 (+ mở rộng), 3 workload + quét k | `./build/knn_bench --suite --repeat 20 --warmup 3 --vary-k --output OUT/results.csv` |
| Một cấu hình đơn lẻ, in top-k | `./build/knn_bench --mode gpu_v2 --N 1000000 --D 128 --k 10` (mode: `cpu`, `cpu_mt`, `gpu_v1`, `gpu_v1_opt`, `gpu_v2`, `gpu_v2_opt`) |
| Kịch bản resident | `./build/knn_bench --suite-resident --queries 1,10,100,1000 --output OUT/resident/results_resident.csv` |
| Một lần tìm resident | `./build/knn_bench --mode gpu_resident --N 1000000 --D 128 --k 10 --batch 100 [--kernel 1\|2\|3]` |
| Quét N (điểm GPU bắt đầu thắng) | `./build/knn_bench --suite --repeat 10 --workloads 1000:128:10,...,3000000:128:10` |
| Kiểm tra exact ở 1M | `./build/knn_bench --mode <m> --N 1000000 --D 128 --k 32 --data grid --show 32` với mọi mode, rồi so các dòng in ra |
| FAISS | `python3 bench/faiss_compare.py OUT/faiss.csv 5 1,10,100,1000` |
| Cấu hình workload tùy ý | `--workloads N:D:k,N:D:k` (dùng cho `--suite` và `--suite-resident`) |

## 6. Cách đối chiếu với kết quả đã công bố

Kết quả công bố nằm ở `bench/results/pcie_x16/` (máy chính) và `bench/results/pcie_x4/`. Khi so với lần chạy của bạn:

- **Tính đúng phải khớp tuyệt đối:**
  - `verify_gpu.txt` có 0 FAIL;
  - mọi dòng trong `results.csv` đều `verified=yes`;
  - `sanitizer.txt` toàn `rc=0`;
  - `review/exact_grid_1m.txt` có 7 mode cho 32 dòng giống hệt nhau. `review/REVIEW.md` mục 5 tự kiểm tra và báo kết quả.

  Những điều này không phụ thuộc phần cứng.
- **Thời gian thì phụ thuộc phần cứng.** Trên cùng loại máy (RTX 3060 + 5600X, PCIe 4.0 x16), median lệch khoảng ±5% là bình thường. Ví dụ, V0 ở 1M đo được 85.6, 86.1 và 88.5 ms trong các lần khác nhau. Riêng CPU-MT thỉnh thoảng có lần chạy chậm bất thường do lập lịch luồng trên máy ảo, nên luôn so bằng median.
- **Các kết luận định tính phải giữ nguyên** trên máy cùng loại:
  1. V2 nhanh hơn V1;
  2. V2-opt nhanh hơn V2;
  3. trên PCIe x16, V2 thắng V0 khi N ≥ 10k;
  4. CPU-MT thắng mọi bản GPU trong contract 1 query mỗi lần gọi;
  5. GPU resident thắng CPU tốt nhất từ N ≥ 1k.
- **Trên máy khác cấu hình:** PCIe x4/x8 làm chậm V1/V2 rất nhiều. GPU mạnh hơn chủ yếu giúp phần resident. CPU nhiều nhân hơn làm CPU-MT mạnh hơn. Hãy ghi lại link PCIe khi báo cáo.

Bảng `bench/results/comparison.md` đặt kết quả của mọi máy trong `bench/results/*/` cạnh nhau, nên dễ so sánh.

## 7. Lần chạy thử tái lập

Sau khi viết hướng dẫn này, `scripts/reproduce_all.sh` đã được chạy lại từ đầu trên cùng máy x16, ở một thời điểm khác. Kết quả nằm ở `bench/results/pcie_x16_repro/`. Phần so sánh được sinh bằng lệnh:

```bash
python3 scripts/compare_runs.py bench/results/pcie_x16 bench/results/pcie_x16_repro > bench/results/pcie_x16_repro/REPRO_CHECK.md
```

Tóm tắt (`REPRO_CHECK.md`):
- **Tính đúng khớp tuyệt đối:**
  - `--verify` cho 299 PASS / 0 FAIL ở cả hai lần;
  - 0 lần chạy có `verified=no`;
  - compute-sanitizer 100/100 lần chạy sạch;
  - kết quả exact ở N = 1M trùng đến từng bit giữa 7 mode **và** với lần chạy công bố.
- **Thời gian (median, tỉ lệ tái lập/công bố):** các mode GPU 0.97–1.03; CPU-MT 0.97–1.03; V0 0.90–0.98, lệch nhiều nhất ở các workload nhỏ dưới 1 ms.
- **5/5 kết luận định tính giữ nguyên:**
  1. V2 nhanh hơn V1;
  2. V2-opt nhanh hơn V2;
  3. V2 thắng V0 khi N ≥ 10k;
  4. CPU-MT thắng các mode GPU spec;
  5. GPU resident thắng CPU tốt nhất ở mọi Q.

## 8. Lỗi thường gặp

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| `CMAKE_CUDA_ARCHITECTURES` / `native` lỗi | CMake < 3.24: thêm `-DCMAKE_CUDA_ARCHITECTURES=86` (RTX 30xx), `89` (RTX 40xx), `80` (A100), `90` (H100). |
| `nvcc fatal: Unsupported gpu architecture` | Toolkit quá cũ so với GPU: dùng CUDA mới hơn hoặc chỉ định kiến trúc thấp hơn. |
| `--verify` báo SKIP cho mọi case GPU | Build với `-DKNN_ENABLE_CUDA=OFF`, hoặc không thấy GPU: kiểm tra `nvidia-smi` và quyền truy cập `/dev/nvidia*` trong container. |
| `CUDA error ... cudaErrorInsufficientDriver` | Driver cũ hơn runtime: cập nhật driver hoặc dùng CUDA toolkit khớp driver. |
| V1/V2 chậm hơn hẳn số công bố | Kiểm tra link PCIe (mục 1). Với x4, H2D chỉ khoảng 2.9 GB/s. |
| Hết bộ nhớ ở workload 3M hoặc batch lớn | Cần khoảng 4 GB RAM trống. Kịch bản resident cần khoảng 1 GB VRAM (X 512 MB + buffer distance 256 MB). |
| `nsys` không có / lỗi quyền | Bước Nsight bị bỏ qua tự động. Trong container có thể cần `--cap-add SYS_ADMIN`, hoặc dùng `--trace=cuda` như script (không cần quyền đặc biệt). |
| `import faiss` lỗi | `pip install faiss-gpu-cu12` (wheel CUDA 12 vẫn chạy được trên driver CUDA 13). Nếu vẫn lỗi thì bỏ qua: mục FAISS trong REVIEW.md sẽ ghi là bỏ qua. |
| Hình không được sinh | Thiếu matplotlib/pandas trên máy đo: xem mục 4 để sinh hình ở máy khác. |
