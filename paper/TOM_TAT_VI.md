# Tóm tắt báo cáo N2

**Tên paper:** Conditioning the Quadratic SPO Surrogate on Executed Actions.

N2 là phương pháp chính được chốt để báo cáo. Kết quả có tín hiệu cải thiện nhưng phụ thuộc môi trường, seed và backbone; paper không tuyên bố đã tìm được cấu hình thắng ổn định trên mọi môi trường.

## Vấn đề và phương pháp

Actor Gaussian sinh action latent có thể vượt biên. Môi trường chỉ thực thi action sau clipping, nhưng loss thông thường vẫn phụ thuộc giá trị latent bị loại bỏ. N2 tích phân phần ngẫu nhiên dư này khi biết action đã thực thi.

Với surrogate SPO

    j(r,A) = A r − |A|(r−1)²/(2ε),

đặt m1=E[r|I], m2=E[r²|I]. N2 dùng

    j_N2 = A m1 − |A|(m2−2m1+1)/(2ε).

Điểm quan trọng là phải giữ moment bậc hai. Thay r bằng m1 trong cả loss sẽ bỏ hạng Var(r|I), tạo objective khác. Paper giải thích thêm: tại old policy, phần bị bỏ có curvature bằng −|A|/ε lần conditional covariance của score. Hai objective có thể cùng giá trị/gradient ban đầu nhưng khác ở các update sau.

Phương pháp dùng ε=0,20 cố định, không thêm mạng học môi trường hay chọn hyperparameter theo từng task. Khi advantage âm, linear term đổi hướng nhưng penalty vẫn dùng |A|; khi advantage bằng0 thì contribution bằng0.

## Điều lý thuyết bảo đảm

Khi old policy cố định, advantage đo được từ thông tin conditioning và các điều kiện khả tích/đổi đạo hàm thỏa mãn, N2 giữ nguyên kỳ vọng surrogate và giảm covariance raw gradient tại một policy cố định. Thông tin conditioning giữ cả giá trị action liên tục ở vùng interior; không chỉ giữ nhãn trái/phải/interior. Khi normalize advantage theo minibatch, thông tin toàn minibatch và membership cũng phải được tính vào giả thiết.

Các bảo đảm này không tự chuyển thành tăng return sau Adam, joint gradient clipping hoặc nhiều epoch trên cùng batch. Paper có phản ví dụ hữu hạn cho cả hai dấu thay đổi return. Với Gaussian, moment bậc hai cũng có miền hữu hạn; mã thực nghiệm dừng khi gặp miền không hỗ trợ/nonfinite, không lén clamp hoặc bỏ mẫu.

## Kết quả thực nghiệm

F là SPO gốc. BC là backbone có time-limit bootstrap và critic half-MSE, không phải behavior cloning. N2–BC chỉ thay estimator actor trên BC. Có108 full-run chính:6 môi trường×6 seed×3 arm; thêm18 F–N2 tạo126 cell duy nhất cho factorial ba seed. Tất cả đã chạy trước vòng viết paper; không chạy lại control cho báo cáo.

| Môi trường | N2–BC so F | N2–BC so BC | Số seed N2 thắng BC |
| --- | ---: | ---: | ---: |
| Ant | +20,80% | +4,61% | 2/6 |
| HalfCheetah | −7,95% | +14,32% | 3/6 |
| Hopper | −16,32% | +22,14% | 4/6 |
| Humanoid | +45,65% | +44,92% | 4/6 |
| HumanoidStandup | +38,36% | −0,89% | 3/6 |
| Walker2d | +5,14% | +1,10% | 3/6 |

Các phần trăm so sánh mean return của tập seed đã quan sát, không phải kết luận có ý nghĩa thống kê. Endpoint là raw return của episode kết thúc trong10% bước cuối training, không phải evaluation độc lập của checkpoint cuối. Mỗi seed có trọng số bằng nhau.

Humanoid có estimator contrast lớn và cùng dấu ở hai block seed. Standup tăng chủ yếu do backbone; không được nhận toàn bộ gain cho N2. HalfCheetah/Hopper giảm so F nhưng tăng so BC: N2 bù được một phần chênh lệch trên backbone này, chưa đưa kết quả vượt F. Ant/Walker có estimator contrast nhỏ và nhạy seed. Bốn môi trường đổi dấu giữa hai block; vì vậy mean thắng5/6 BC không chứng minh tính ổn định.

Trên backbone F, N2 chỉ thắng3/6 task mean ở factorial ba seed. Đây là bằng chứng mô tả rằng hiệu ứng estimator phụ thuộc backbone; BC thay hai thành phần cùng lúc nên chưa tách được riêng bootstrap và critic MSE.

## Giải thích tăng/giảm và giới hạn của bằng chứng

Phân rã BC−F và N2–BC−BC giúp phân biệt các tương phản endpoint, chưa phải causal mediation. Đã tìm thấy cơ hội giảm nhiễu ở cả task tăng và giảm; vì vậy “HalfCheetah không có nhiễu để giảm” không phải lời giải thích phù hợp.

Một intervention trên trạng thái HalfCheetah cho thấy đổi target advantage có thể đổi mạnh hướng gradient actor, trong khi đổi riêng critic target gần như giữ hướng. Tuy nhiên, phép đo episode return từ cùng post-batch state cho chênh lệch +13,38 với MCSE22,41,16 noise unit tăng/16 giảm. Kết quả chưa đủ bằng chứng và đóng ở budget định trước;32 noise unit không phải32 training seed. Chưa giải thích nhân quả đầy đủ hai suy giảm full-run, và cơ chế target này chưa được chứng minh đặc thù N2.

## Đóng góp và limitations

Đóng góp được bảo vệ là estimator conditional cho toàn bộ quadratic SPO, công thức Gaussian có xử lý moment bậc hai, phân tích phạm vi lý thuyết và thực nghiệm có đối chứng backbone/estimator. Ý tưởng chung khai thác clipping để giảm variance đã có CAPG/MPG; paper không nhận là phát minh mới của nguyên lý conditioning.

Các giới hạn còn lại gồm số seed nhỏ và dữ liệu đã được quan sát trong phát triển; hiệu ứng phụ thuộc backbone; chưa đạt5/6 task mean so SPO gốc; chưa giải thích nhân quả đầy đủ các suy giảm; chỉ khảo sát N2 trên kiến trúc3 layer và sáu MuJoCo task; miền moment/numerical của Gaussian; chưa có so sánh tốc độ trên phần cứng ghép cặp. Các nhánh asymmetry và guard không được dùng để thay thế các kết quả bất lợi của N2 cố định.

## Cách đọc paper

Bảng1 giữ bố cục môi trường/index của SPO, gồm return và ratio deviation. Bảng2 giữ thứ tự hyperparameter MuJoCo của paper gốc. Số công bố gốc được đặt riêng trong phụ lục, tránh trộn seed và điều kiện runtime khác nhau. Các bảng còn lại trình bày effect, block seed, factorial, từng seed, độ phân tán theo cặp, control compatibility và chi phí. Figure1 là đường học sáu task; Figure2 đối chiếu backbone/estimator và từng cặp seed.

ARC18/DeepSeek đã thực hiện một phản biện thật với ba góc nhìn mô phỏng trong cùng response. Codex kiểm tra và xử lý từng góp ý, giữ cả nhận xét sai hoặc chưa đủ căn cứ trong hồ sơ. Đây là hỗ trợ biên tập/phản biện, không thay thế bằng chứng khoa học.
