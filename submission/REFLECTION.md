# Phản tư Day 22 · Đặng Nguyễn Nhật Minh

## 1. Nhóm không có tín hiệu học

Với 8 lượt Bernoulli độc lập có p = 0,95, xác suất cùng đúng hoặc cùng sai là 0,95⁸ + 0,05⁸ ≈ 66,342%. Khi reward bằng nhau, mọi advantage đều bằng 0. Với β = 0, nhóm này đóng góp gradient chính sách bằng 0, dù các nhóm khác vẫn có thể cập nhật mô hình. Trung bình 60 bước trong `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl` lần lượt là 61,67% và 67,92%. Mức gần 66,342% không xác nhận giả định p cố định vì độ khó, chính sách và reward thay đổi.

## 2. Tính đúng hay trình bày đúng?

Từ `results/own/heldout.jsonl`, lấy cả mẫu thường lẫn greedy, lọc bằng `parse_final_line(text) is not None`, rồi cộng điểm `verify_final_line` có xét truncated. Trong 1.000 completion mỗi mô hình, tỷ lệ đúng trong số đạt C1 là Base 538/996 = 54,02%, GRPO 957/992 = 96,47%, DAPO 977/999 = 97,80%. Format chỉ tăng 0,3 điểm phần trăm từ Base sang DAPO, trong khi độ chính xác có điều kiện tăng gần 43,8 điểm. Phần lớn lợi ích đến từ tính đúng. Mẫu số ở đây khác pass@1 vì có thêm greedy và đã lọc format.

## 3. Vì sao thứ hạng thay đổi theo k?

Với bốn mẫu, một bài đúng một lần và một bài đúng bốn lần đều có pass@4 bằng 1, nhưng pass@1 lần lượt là 0,25 và 1. Theo `results/metrics.json`, DAPO hơn GRPO 2,5 điểm pass@1 nhưng cùng đạt 99,5% pass@4. Entropy trung bình 60 bước của DAPO thấp hơn (0,06848 so với 0,12205 trong hai log train). Phân phối tập trung có thể giúp tái hiện đáp án đúng, nhưng cũng có thể lặp lại lỗi. Entropy train không đo trực tiếp tính đa dạng trên held-out.

## 4. Độ bất định và cỡ mẫu

Trong `results/metrics.json`, CI 95% của DAPO − GRPO cho pass@1 là [0,875% đến 4,25%], không chứa 0. Với pass@4, CI [0 đến 0] chứa 0. Xấp xỉ CI chuẩn đối xứng cho pass@1 cho SE ≈ (0,0425 − 0,00875)/3,92 = 0,00861 trên 200 bài. Nếu các ID độc lập trong mỗi họ, giữ tỷ trọng họ và phương sai chênh lệch ghép cặp, SE giảm theo 1/√n. Để phát hiện chênh lệch 3 điểm phần trăm với kiểm định hai phía α = 5% và power 80%, cần khoảng 200 × [(1,96 + 0,84) × 0,00861 / 0,03]² ≈ 129,2, làm tròn lên 130 bài. Đây là ước lượng cho thiết kế tương tự, không xem bốn mẫu của mỗi bài là bốn bài độc lập.

## 5. Phép đối chứng tiếp theo

Kết luận hiện tại áp dụng cho toàn bộ cấu hình DAPO. Để tách ảnh hưởng của Clip-Higher, tôi đề xuất chạy hai nhánh trên cùng 240 ID DAPO, cùng checkpoint gốc, thứ tự dữ liệu, loss, mask, reward, dynamic sampling và 60 bước. Chỉ đổi epsilon_high từ 0,28 xuống 0,20, giữ epsilon thấp ở 0,20. Ghép cặp seed giữa hai nhánh, lặp nhiều seed và so pass@1, entropy, clip ratio và chi phí sinh trên dev. Không điều chỉnh theo held-out đã xem. Cấu hình tham chiếu nằm trong `rlvr/profiles.py` và `results/calibration.json`.

## 6. Dấu hiệu reward hacking

Tôi sẽ theo dõi chênh lệch điểm yếu − C1 trên cùng completion, FPR trên ca âm và accuracy C1 trên dev. Reward train tăng trong khi accuracy C1 đứng yên hoặc giảm là lý do kiểm tra các mẫu bất đồng. Ví dụ dấu trừ Unicode cho thấy cách tăng điểm mà phép tính vẫn sai. Trong `results/hacking.json`, FPR yếu là 62,5% dù inflation quan sát trên từng họ bằng 0. Hai phép đo trả lời hai câu hỏi khác nhau về khả năng bị đánh lừa và mức độ xảy ra trong run này.

## 7. Chọn phương pháp theo tín hiệu thu được

- **RLVR** phù hợp khi tính tồn kho có đáp án kiểm chứng độc lập từ sổ giao dịch. Tín hiệu là kết quả đối chiếu số nguyên, hợp đồng đầu ra và trạng thái cắt.
- **SFT** phù hợp khi chuẩn hóa phiếu giao nhận thành JSON và có các cặp phiếu gốc cùng bản nhập chuẩn đã được nhân viên duyệt.
- **DPO** phù hợp khi chọn cách giải thích một giao dịch bị từ chối. Có thể thu cặp câu trả lời được ưu tiên và bị loại cho cùng yêu cầu dựa trên đánh giá của nhân viên về độ rõ ràng và thái độ.

## Khai báo AI

Tôi dùng ChatGPT/Codex để đọc yêu cầu, tạo mã triển khai và kiểm thử, chuẩn bị notebook Colab, viết lệnh PowerShell, phân tích log, đề xuất ngưỡng và soạn bản thảo báo cáo cùng phần phản tư. Tôi chạy các lệnh trên Windows và Colab, kiểm tra kết quả qua preflight, kiểm thử công khai, check-run, trace, khóa protocol trước held-out và chạy lại phép chấm reward. Bộ kiểm thử công khai ghi nhận 83 ca đạt, 2 ca không được chọn. Kết quả này chưa bao gồm test ẩn.
