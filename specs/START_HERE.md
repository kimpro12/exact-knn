# GPU Exact kNN — Bộ phân việc cho hai Claude Code

Ngày biên soạn: 30/10/2026. Đây là *spec/bàn giao*, **không phải code implementation đã test**.

## File cần đọc trước khi code

1. `MASTER_SPEC.md`: yêu cầu sản phẩm, API, dữ liệu, V0/V1/V2, correctness, benchmark, acceptance.
2. `include/knn_api.hpp`: **file header frozen thực tế**, copy nguyên vào repository và commit trước.
3. A đọc thêm `GPU_SPEC.md`; B đọc thêm `CPU_EVAL_SPEC.md`.
4. Cả hai đọc `INTEGRATION_SPEC.md` trước khi merge.

## Phân công theo hạng mục

- **Người A:** toàn bộ CUDA/GPU V1 distance + V2 hierarchical Top-k, GPU timing, report CUDA. Không sửa CPU benchmark / tests.
- **Người B:** CPU V0, CPU Top-k & V1 wrapper, independent correctness, benchmark end-to-end, plotting, build/CLI/README, report thực nghiệm. Không sửa CUDA kernels.

## Hai PDF giao việc

- `Phan_cong_Nguoi_A_GPU.pdf`
- `Phan_cong_Nguoi_B_CPU_Eval.pdf`

**Lưu ý:** GPU V1/V2 hỗ trợ k≤min(N,32); V0 chấp nhận mọi k 1..N. Test N=20,k=20 được hỗ trợ. V2 tuyệt đối không copy N distances về CPU để chọn. Test GPU phải chạy trên GPU thật; không bịa benchmark. Nếu không có CUDA toolkit khi B code độc lập, B có thể cấu hình CMake `-DKNN_ENABLE_CUDA=OFF` để chạy CPU tests.
