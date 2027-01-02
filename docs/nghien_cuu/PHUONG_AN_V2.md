# Vòng V2: dữ liệu mới và mô hình mới (đăng ký TRƯỚC khi tải và chạy)
Mục tiêu: cải tiến ML, lấy thêm dữ liệu miễn phí.

## Ràng buộc
- Holdout (từ 24/12/2024) ĐÃ DÙNG. Không chạy lại, không tính IC hay hiệu suất nào từ mốc đó. Bản V2 chỉ được kiểm bằng giao dịch giả lập từ nay về sau.
- Các năm 2020-2024 đã bị nhìn nhiều lần. Nếu kéo dài được dữ liệu, các năm test trước 2020 là đoạn ML chưa từng nhìn: báo RIÊNG và coi là bằng chứng chính.
- Dữ liệu mới ghi vào thư mục mới `data/raw/<nguồn>`, `data/processed/stocks_v2/`. Không ghi đè file đang có, không đổi `active_model`, `config/strategy.yaml` hiện hành.
- Điểm thời gian: chỉ dùng thông tin có ngày nộp/công bố < ngày tín hiệu. Không điền dữ liệu thiếu bằng số tương lai, không bịa.

## Đặc trưng mới
1. Nội bộ (SEC Form 4, cửa sổ 90 và 180 ngày theo ngày NỘP): chỉ mua/bán thị trường mở (mã P, S), số người mua khác nhau, giá trị mua ròng chia vốn hóa, có lãnh đạo cấp cao mua hay không.
2. Bất ngờ lợi nhuận: EPS quý trừ EPS cùng quý năm trước, chia độ lệch chuẩn 8 quý trước (tối thiểu 4); số lần công bố đầu tiên, không dùng số điều chỉnh sau. Tương tự cho doanh thu.
3. Phản ứng quanh ngày công bố (8-K mục 2.02): lợi suất vượt S&P 500 từ phiên trước tới phiên sau công bố; số ngày từ lần công bố gần nhất.
4. Bán khống (FINRA): chỉ dùng nếu lịch sử miễn phí phủ được từ 2017 trở về trước; không thì bỏ, ghi lý do.

## Phương án (tối đa 6, không thêm)
- V1 Ridge, đặc trưng cũ + mới, nhãn 3 tháng.
- V2 LightGBM, như trên.
- V3 trung bình hạng của Ridge và LightGBM, nhãn là trung bình hạng 1, 3, 6 tháng.
- V4 "chỉ số có nghiêng": điểm V3, bắt đầu từ tỷ trọng vốn hóa các mã trong vũ trụ, nghiêng theo điểm, sai số theo dõi mục tiêu 3%/năm, trần lệch 2%/mã, 5%/ngành.
- V5 dự báo rủi ro: mô hình HAR dự báo biến động S&P 500 tháng tới, tỷ trọng = min(1, 15%/dự báo), còn lại tiền mặt.
- V6 V4 nhân tỷ trọng của V5.
V1-V3 dùng cách xây danh mục "tối ưu" như bản Ridge hiện tại. Lưới tham số và cách chọn theo thời gian giữ như `alpha/ml.py`. Đệm (purge) phải theo nhãn dài nhất (6 tháng với V3).

## Quy tắc chốt trước
Đạt khi đủ cả ba, trên đoạn test gộp và so với S&P 500 tính cổ tức:
1. Sharpe sau phí cao hơn mốc, và vẫn cao hơn khi phí gấp đôi, giảm sâu không tệ hơn mốc.
2. Phương án có chọn mã (V1-V4, V6): rank IC ngoài mẫu trung bình > 0 với t-stat (Newey-West) > 2.
3. Đúng dấu (hơn mốc) ở cả đoạn trước 2020 và 2020-2024, nếu có đoạn trước 2020.
Báo thêm: khoảng tin cậy bootstrap, Deflated Sharpe tính mọi lần thử cũ và mới, PBO, và so với chính mô hình đó khi KHÔNG có đặc trưng mới (đo dữ liệu mới có giúp không). Không đạt thì nói không đạt.
