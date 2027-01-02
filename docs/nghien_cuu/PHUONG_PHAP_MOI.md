# Thử các phương pháp mới (đăng ký, TRƯỚC khi chạy)
Bảy nhóm phương pháp được cân nhắc. Mục tiêu: chỉ đưa vào trang quyết định những thứ đo được là có ích ở kỳ nắm giữ vài tháng tới một năm.

Dữ liệu: `stocks_v2` (thành viên S&P 500 đúng thời điểm, hồ sơ dùng khi filed < t) và chỉ số/French, tất cả CẮT trước 24/12/2024. Không đụng holdout.
Hai đoạn: **tìm** tới 31/12/2017, **kiểm** 2018 tới 23/12/2024 (riêng N6: 1946-1999 và 2000-2024). Đoạn kiểm đã bị các vòng trước nhìn qua, nên là bằng chứng yếu hơn dữ liệu mới. Tham số dưới đây khóa, không chỉnh sau khi thấy kết quả.

| Mã | Phương pháp | Cách đo | Đạt khi |
|---|---|---|---|
| N1 | Dự báo biến động 22 phiên: EWMA 0,94, GARCH(1,1), EGARCH(1,1), HAR; mốc: 252 phiên | QLIKE, 60 mã S&P 500 thanh khoản nhất đầu mỗi năm và chỉ số | QLIKE thấp hơn mốc ở cả hai đoạn |
| N2 | Hiệp phương sai: Ledoit-Wolf, khử nhiễu Marchenko-Pastur, 5 nhân tố PCA; mốc: mẫu thô | biến động thực 63 phiên của danh mục phương sai nhỏ nhất, 100 mã thanh khoản nhất | thấp hơn mốc ở cả hai đoạn |
| N3 | Chia vốn trên đúng các mã qua bộ lọc tăng trưởng (D39): nghịch đảo biến động, chia đều rủi ro (ERC), HRP, phương sai nhỏ nhất, CVaR nhỏ nhất; mốc: chia đều. Trần 10%/mã, cân mỗi quý, phí 10 bps | Sharpe, giảm sâu | Sharpe cao hơn chia đều VÀ giảm sâu không tệ hơn, ở cả hai đoạn |
| N4 | Tín hiệu cắt ngang: đà tăng phần dư FF5, s-score OU trên phần dư PCA, độ dốc xu hướng Kalman, biến động riêng thấp, bất ngờ lợi nhuận, tăng trưởng doanh thu, thay đổi biên; và ElasticNet gộp (học tới 2017) | rank IC với lãi 3 tháng sau (OU: 1 tháng), t Newey-West | cùng dấu dương và t >= 2 ở cả hai đoạn |
| N5 | Cặp cùng ngành: Engle-Granger p < 0,05 và Johansen, chu kỳ nửa đời OU 5-40 phiên; hedge cố định hoặc Kalman. Học 252 phiên, giao dịch 126 phiên, vào 2, ra 0, cắt 4 độ lệch, 20 cặp, phí 10 bps mỗi chân | Sharpe và khoảng 95% | cận dưới 95% > 0 ở đoạn kiểm và Sharpe > 0 ở đoạn tìm |
| N6 | Trạng thái thị trường: Markov hai trạng thái (học lại mỗi năm), so trung bình 200 ngày và mua giữ, phí 10 bps | Sharpe, giảm sâu | Sharpe cao hơn mua giữ và giảm sâu ít hơn, cả hai đoạn |

Số lần thử ghi vào `experiments.csv`, stage `N`, market `methods`.

## Không thử, và vì sao
- Vi cấu trúc (Avellaneda-Stoikov, OBI, Hawkes, queue-reactive): cần dữ liệu sổ lệnh từng mili giây và chỗ đặt máy cạnh sàn. Kỳ nắm giữ ở đây là tháng, không dùng tới.
- Bề mặt biến động (Dupire, Heston, SABR, SVI): không có lịch sử giá quyền chọn miễn phí; hệ thống không giao dịch quyền chọn.
- LSTM, Transformer, TCN, RL: chỉ khoảng 120 kỳ tháng, và mô hình tuyến tính lẫn LightGBM đều có IC ngoài mẫu bằng 0. Thêm độ phức tạp vào chỗ không có tín hiệu chỉ thêm nhiễu.
- XGBoost, CatBoost: cùng họ với LightGBM đã thử. Black-Litterman: cần dự báo lãi có ích; IC bằng 0 thì nó quay về tỷ trọng vốn hóa.
- NLP tin tức, chuỗi cung ứng, on-chain: không có nguồn lịch sử miễn phí gắn thời điểm chuẩn. Funding và bất ngờ lợi nhuận đã thử (họ H, I).

## N7, đăng ký thêm sau khi thấy N2-N6, TRƯỚC khi chạy N7
Lý do: N3 cho thấy bộ lọc tăng trưởng đứng một mình thua xa S&P 500 (2018-2024: 3,3%/năm so 14,0%), chủ yếu vì sau các đợt sập không còn mã nào qua lọc nên ôm tiền mặt. D39 đo thiếu điều này: chỉ lấy trung bình các quý CÓ mã.
Yêu cầu: danh mục toàn cổ phiếu riêng lẻ, không quỹ. Bốn bản, cân mỗi quý, phí 10 bps, trần 10%/mã:
- a. Tăng trưởng, chia đều, thiếu mã thì tiền mặt (chính là N3 chia đều).
- b. Như a, chỗ trống lấp bằng lõi.
- c. Lõi: 50 công ty lớn nhất theo vốn hóa, tỷ trọng theo vốn hóa.
- d. 70% lõi + 30% b.
Luật chọn cho trang quyết định: dùng d nếu Sharpe của d không kém c quá 0,05 ở cả hai đoạn; không thì dùng c. Không bản nào được gọi là "hơn S&P 500" nếu khoảng 95% của chênh Sharpe chứa 0.
