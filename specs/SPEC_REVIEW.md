# Rà soát kỹ thuật — GPU exact kNN / 30-10-2026

## Những gì đã kiểm tra

- Đọc đề cương 13 trang `Ke_hoach_BTL_GPU_Exact_kNN_CUDA(2).pdf`.
- Không tìm được `GPU_SPEC.md`, `CPU_EVAL_SPEC.md`, `MASTER_SPEC.md` hiện hữu trong Library hoặc file đính kèm tại thời điểm yêu cầu. Hai "spec" trước đó mới là đề xuất trong hội thoại. Vì thế đã **viết mới** master + hai implementation specs + integration spec, chứ không nhận xét như đã audit các file chưa tồn tại.
- Tạo file header `include/knn_api.hpp`, compile/syntax check C++17 thành công.
- Tạo và render hai PDF giao việc, kiểm tra bố cục và font tiếng Việt.

## 9 quyết định/điểm sửa đã khóa

| Mức | Rủi ro | Cách khóa trong spec |
|---|---|---|
| Critical | Hai agent định nghĩa API khác nhau | Header `include/knn_api.hpp` duy nhất; đổi signature cần 2 owner duyệt. |
| Critical | V1 bị cả A và B cùng implement | A owns GPU distances; B owns CPU Top-k + V1 wrapper. |
| Critical | V2 lén trả N distances về CPU và chọn Top-k | V2 only GPU selection, D2H k neighbors. |
| High | k=N trong test nhưng GPU k≤16 | Phạm vi GPU 1≤k≤min(N,32), N20/k20 pass; ngoài giới hạn phải báo lỗi. |
| High | Partial CUDA block đọc OOB/chọn sentinel | Pad INF+INT_MAX, k slots per group, final selects only valid results. |
| High | Mất original ID / ties trong selection đa tầng | Strict `(distance2,original_id)` và track winning shared-memory slot. |
| High | CPU/GPU float differences gây test sai | Integer-distance stable fixtures; float abs/rel tolerance; không dùng fuzzy comparator. |
| High | Benchmark GPU compute-only vs CPU end-to-end | Benchmark B đo toàn API steady_clock; A đo CUDA components riêng. |
| Medium | Người B phải đợi GPU mới phát triển | `-DKNN_ENABLE_CUDA=OFF`, CPU tests standalone; mock only test/dev. |

## Giới hạn, chưa được chứng minh

- **Chưa có implementation V0/V1/V2**, chưa chạy correctness hay benchmark trên GPU thật. Các điều kiện trong spec là **tiêu chí nghiệm thu tương lai**, không phải kết quả PASS.
- Phân công theo quyền sở hữu module và trách nhiệm nghiệm thu, không định lượng đóng góp theo phần trăm.
- GPU k giới hạn 32 là giới hạn chủ động phù hợp bài học, không phải giải pháp k bất kỳ tới N. Muốn hỗ trợ k>N32 cần thay contract và thiết kế algorithm.
- GPU "exact" nghĩa là xét toàn bộ ứng viên và Top-k không xấp xỉ theo float distances đã tính; CPU/GPU không đảm bảo bitwise identical do số học floating point.
- Hiệu năng thực tế phụ thuộc GPU, memory traffic, kernel launches, k rounds; V2 có thể chậm hơn CPU trong một số cấu hình.

## Ưu tiên trước khi khởi động Claude Code

1. Commit frozen `include/knn_api.hpp` + 4 spec trong repo chung.
2. Tạo hai branch cùng base commit, chỉ sửa files theo ownership.
3. B chạy CPU tests trước; A chạy GPU local tests độc lập.
4. Merge và chạy tests trên GPU thật; chỉ lấy benchmark thật để viết báo cáo.
