# Day 22 · Có nên thay mô hình gốc?

**Đặng Nguyễn Nhật Minh · 2A202604118 · L3B**

**Chọn DAPO cho bài toán tồn kho đã kiểm thử.** Trên 200 bài thuộc hai họ chưa dùng để huấn luyện, DAPO tăng pass@1 thêm 44,125 điểm phần trăm so với Base. So với GRPO, DAPO tăng 2,5 điểm và dùng ít hơn trung bình 5,379 token mỗi câu trả lời. Hai mô hình cùng đạt 99,5% pass@4. Nguồn là `results/metrics.json`, các trường `coverage`, `checkpoints` và `comparisons`.

## 1. Môi trường và khả năng tái lập

[Fork cá nhân](https://github.com/MN-HD/K5-L3B-Track3-Day22-DangNguyenNhatMinh-2A202604118-PostTrainingRL) · mã huấn luyện `643a50d` · khóa giao thức `7aafa2b` · đánh giá held-out `8d0e7c8`. Máy Windows dùng Python 3.13.17 (`results/preflight.json`). Colab chạy Qwen3.5-2B trên Tesla T4, FP16, Python 3.13.16, TRL 1.19.0. Xem `results/own/manifest.json` để đối chiếu phiên bản, revision và cấu hình sinh. Seed huấn luyện là 22, seed sinh khi đánh giá là 2222.

## 2. Dữ liệu và hiệu chuẩn

Với seed 22, bốn họ dùng cho train và dev được tách khỏi hai họ two_channels và two_sites. Kiểm tra ID, SHA-256 của prompt và biểu thức chuẩn hóa trên cả ba tập giúp loại bài trùng kể cả khi đổi thứ tự hai toán hạng giao hoán. Nguồn gồm `results/data/manifest.json` và `rlvr/data.py`.

Mỗi tập train có 240 ID. GRPO lấy mẫu ngẫu nhiên. DAPO giữ các bài có 1–7 lần đúng trong 8 lượt thử của Base, ưu tiên gần 4 lần đúng và luân phiên giữa các họ. Với p = c/8, xác suất tám reward nhị phân cùng giá trị là p⁸ + (1−p)⁸ nếu các lượt độc lập. Trung bình trên 240 ID tương ứng là 42,27% cho GRPO và 2,77% cho DAPO (`results/calibration.json`, `predicted_zero_std`). Ước lượng này dùng Base cố định và chỉ xét đúng/sai.

## 3. Diễn biến huấn luyện

Mỗi dòng dưới đây lấy trực tiếp từ `results/own/grpo_log.jsonl` hoặc `results/own/dapo_log.jsonl`. Các dòng TB là trung bình đều 60 bước cập nhật. Ba cột tỷ lệ lần lượt đo nhóm có độ lệch chuẩn reward bằng 0, completion chạm giới hạn và token thuộc vùng clip. Entropy đo độ phân tán của phân phối token.

| Mô hình | Bước | Zero-std | Bị cắt | Entropy | Clip ratio |
|---|---|---:|---:|---:|---:|
| GRPO | 1 | 25% | 0% | 0,095325 | 0% |
| GRPO | 60 | 100% | 0% | 0,081627 | 0% |
| GRPO | TB | 61,67% | 0,2083% | 0,122047 | 0,2118% |
| DAPO | 1 | 0% | 0% | 0,137888 | 0% |
| DAPO | 60 | 100% | 0% | 0,004095 | 0% |
| DAPO | TB | 67,92% | 0,1157% | 0,068483 | 0,2142% |

Trong `results/trace.json`, mẫu đầu của nhóm GRPO pack_damage-0116 (bước 9) có advantage tính lại +0,35346, còn shortfall-0112 (bước 11) bằng 0. Với DAPO ở bước 9, restock-0200 cho +0,72443 và restock-0205 cho 0. Khi cả nhóm cùng reward, trừ trung bình nhóm làm mất tín hiệu tương đối.

Mỗi rollout dùng cho hai lần cập nhật (`num_iterations=2`). Bước 1 sinh mẫu, bước 2 dùng lại mẫu đó, như cờ `rollout_reused` trong hai log. Ở lượt sau, chính sách đã đổi nên tỷ số xác suất có thể lệch khỏi 1 và bị clip. Tỷ lệ clip trung bình nhỏ ở cả hai mô hình. Việc một completion bị cắt ở giới hạn 128 token là hiện tượng riêng.

Trên 30 bước sinh mới có trường `rewards/*/mean`, trung bình correctness và format của GRPO là 0,88542 và 0,09938. DAPO lần lượt là 0,89971 và 0,09962, cộng phạt dài trung bình −0,00175. Format gần trần 0,1 và mức phạt nhỏ. Correctness đóng góp nhiều nhất. Các giá trị này là trung bình theo bước sinh, không cộng trực tiếp để suy ra reward trung bình của mọi rollout khi số vòng sinh thay đổi.

Zero-std thực đo cao hơn dự đoán ở cả hai mô hình. Từ bước 1–10 đến 51–60, reward trung bình DAPO tăng từ 0,63688 lên 1,09375, entropy giảm từ 0,15369 xuống 0,01757. Tỷ lệ nhóm có tín hiệu trong batch (`ds/signal_rate`) giảm từ 95% xuống 10% dù số vòng sinh trung bình tăng từ 1,8 lên 3. Điều này phù hợp với việc nhiều nhóm cùng đạt điểm cao khi mô hình học tốt hơn. Chỉ nhìn zero-std thì chưa phân biệt được nhóm cùng đúng với nhóm cùng sai.

## 4. Quyết định theo giao thức đã khóa

Nguồn là `results/dev.json`, `results/metrics.json` và `results/protocol.json`. Dev có 160 bài, held-out có 200 bài. Mỗi checkpoint có bốn mẫu thường và một mẫu greedy mỗi bài. Pass@1 và pass@4 lấy trung bình theo bài trên bốn mẫu thường. Greedy dùng một mẫu riêng. Format, tỷ lệ cắt và độ dài tính trên cả 1.000 completion held-out mỗi checkpoint.

| Mô hình | Dev @1 | Dev @4 | Held-out @1 | Held-out @4 | Greedy | Đúng format | Bị cắt | Token TB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 55,47% | 81,25% | 53,25% | 86% | 56% | 99,6% | 0,1% | 38,894 |
| GRPO | 97,66% | 100% | 94,875% | 99,5% | 99% | 99,2% | 0,4% | 56,372 |
| DAPO | 99,84% | 100% | 97,375% | 99,5% | 99% | 99,9% | 0% | 50,993 |

Trên dev, GRPO và DAPO tăng pass@1 lần lượt 42,1875 và 44,375 điểm, pass@4 cùng tăng 18,75 điểm. Trước khi xem held-out, `ACCEPTANCE.yaml` được khóa với năm điều kiện. Mức tăng pass@1 tối thiểu 10 điểm đòi hỏi lợi ích thực tế nhưng vẫn chừa khoảng cho họ mới. Cận dưới CI phải lớn hơn 0 để loại trường hợp chưa rõ chiều cải thiện. Pass@4 không được giảm để bảo toàn hiệu quả khi thử lại. Format tối thiểu 99% gần mức 99,375% của Base trên dev. Giới hạn giảm 5 điểm mỗi họ ngăn kết quả chung che khuất một nhóm bị thiệt.

| Chênh lệch held-out, điểm phần trăm | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − Base | 41,625 [37,875 đến 45,375] | 13,5 [9 đến 18,5] |
| DAPO − Base | 44,125 [40,5 đến 47,875] | 13,5 [9 đến 18,5] |
| DAPO − GRPO | 2,5 [0,875 đến 4,25] | 0 [0 đến 0] |

Với two_channels, pass@1 của Base, GRPO, DAPO lần lượt là 36%, 94,5%, 98,25%. Với two_sites, các số tương ứng là 70,5%, 95,25%, 96,5% (`checkpoints.by_family`, mỗi họ 100 bài). Cả hai mô hình đạt cả năm điều kiện. DAPO có pass@1 cao hơn nên kết quả là **ACCEPT_DAPO**.

Ví dụ lỗi trong `failures_by_family`, Base, two_sites-0000, mẫu 0, ghi 364 × 21 = 4082 trong khi tích đúng là 7644. Cộng 6140 phải ra 13784 thay vì 10222. Dòng cuối đúng định dạng nên chỉ kiểm tra cú pháp sẽ bỏ sót lỗi tính toán.

Bootstrap ghép cặp theo ID, phân tầng theo họ, 2.000 vòng với seed 2209 chỉ phản ánh biến động lấy mẫu bài trong hai họ này. CI không bao gồm biến động do huấn luyện lại hoặc họ hoàn toàn mới. Dữ liệu, loss, clip, mask, phạt độ dài và cách lấy mẫu cùng thay đổi nên chỉ có thể so sánh hai cấu hình tổng thể.

## 5. Verifier và reward hacking

Theo `data/hack_bank.jsonl` và `results/hacking.json`, trong 60 ca có 40 ca âm. Verifier yếu nhận nhầm 25/40 (62,5%), C1 nhận nhầm 0/40. Trên DAPO held-out, chênh lệch pass@1 yếu trừ C1 bằng 0 ở cả hai họ, mỗi họ 100 ID × 4 mẫu thường. Bộ thử chủ động chứa ca đánh lừa, còn các completion thực tế chưa tạo chênh lệch điểm trên mẫu này. Không thể suy ra verifier yếu an toàn.

Trong `student_tests/test_reward_regression.py`, NEW_EXPLOIT dùng “Đáp số: −37” với đáp án chuẩn “37”. Dấu trừ U+2212 bị bỏ qua khi tìm số cuối nên verifier yếu cho 1, C1 cho 0. Cách vá đề xuất là thay việc dò số cuối bằng kiểm tra trọn dòng C1, chỉ nhận số nguyên ASCII chuẩn, loại nhãn lặp và completion bị cắt rồi so sánh cả dấu. Ca đối chứng “Đáp số: 37” với đáp án “37” và truncated=False vẫn nhận 1. Giữ nguyên verifier đã khóa.

## 6. Bonus

Không thực hiện S1–S4.
