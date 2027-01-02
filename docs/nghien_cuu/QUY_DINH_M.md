# M. Luật thử, chốt TRƯỚC khi chạy

**Dữ liệu.** `stocks_v2`, thành viên S&P 500 đúng thời điểm, cắt trước 24/12/2024. Vốn hóa và báo cáo tài chính chỉ có từ 04/2009, nên chuỗi tuần bắt đầu 01/2010. HỌC từ 2010; **TÌM** 01/2013-12/2017; **KIỂM** 01/2018-23/12/2024, mở một lần sau khi khóa. Đoạn KIỂM này đã được phòng L dùng cho giả thuyết khác, nên nó không còn hoàn toàn mới. Đoạn sau 24/12/2024: chỉ đo rủi ro, không tính lãi lỗ; sổ giả lập chỉ đi tới từ hôm nay.

**Thời gian.** Tín hiệu lấy ở phiên cuối mỗi tuần (t), khớp ở giá đóng cửa t+1, lãi tính từ t+1.

## M1. Mô hình rủi ro
Hồi quy chéo mỗi ngày: thị trường + 11 ngành + 11 phong cách (beta, cỡ, cỡ phi tuyến, đà, biến động riêng, B/P, lợi suất lợi nhuận, tăng trưởng, đòn bẩy, thanh khoản, cổ tức). Độ phơi nhiễm lấy ở phiên cuối tuần trước. Tham số USE4S giữ nguyên, không dò.
So với Ledoit-Wolf 252 phiên trên lãi 5 phiên kế tiếp: danh mục 50 công ty lớn, 50 danh mục mua ngẫu nhiên, 50 danh mục mua/bán khống ngẫu nhiên, danh mục phương sai nhỏ nhất. Đo: tỷ số thiên lệch (1 là đúng) và QLIKE.
**Dùng cho bộ tối ưu nếu ở TÌM:** tỷ số thiên lệch trung bình trong 0,8-1,2 và QLIKE trung bình không kém Ledoit-Wolf quá 0,02. Trượt thì bộ tối ưu dùng Ledoit-Wolf.

## M2. Bộ tín hiệu và cách gộp
Trên 200 tín hiệu, dấu chốt trước theo tài liệu. Mỗi tuần: xếp hạng trong thành viên, khử ngành, beta, cỡ. Mỗi tín hiệu thành một chuỗi lãi tuần. Báo số tín hiệu độc lập thật = (Σλ)²/Σλ² của ma trận tương quan.
Năm cách gộp, học lại mỗi 13 tuần chỉ bằng quá khứ:
- C1 chia đều, dấu theo tài liệu.
- C2 chia đều trong họ rồi chia đều giữa các họ, dấu theo tài liệu.
- C3 lãi trung bình co về 0 (Bayes thực nghiệm) chia phương sai.
- C4 ridge kiểu Kozak-Nagel-Santosh, mức co chọn bằng kiểm định chéo 3 khúc trong phần học.
- C5 hồi quy kiểu Kakushadze, cửa sổ 104 tuần.
Điểm cuối là trung bình 4 tuần gần nhất.

**Phép thử giả bắt buộc trước khi chạy thật:** (a) xáo lãi giữa các mã trong tuần: IC trung bình phải quanh 0; (b) cài lợi thế yếu vào 60 tín hiệu: các cách gộp phải tìm ra.

## M3. Bộ tối ưu
Lãi kỳ vọng 4 tuần = 0,02 x biến động riêng 4 tuần x điểm chuẩn hóa. Tối đa lãi kỳ vọng trừ phí.
- **Mua/bán khống (LS):** tổng 0; tổng hai phía tối đa 200% vốn; mỗi mã tối đa 1,5%; ngành ±2%; beta ±0,02; cỡ ±0,10; phong cách khác ±0,30; biến động dự báo tối đa 6%/năm.
- **Chỉ mua (LO):** quanh danh mục 50 công ty lớn; lệch mỗi mã ±2%, ngành ±3%, beta ±0,03, sai lệch theo mốc tối đa 3%/năm; trần 10% một mã.
Phí theo `config/costs.yaml` (3 điểm cơ bản nửa chênh giá, phí SEC); phí vay bán khống 0,5%/năm (giả định cho công ty lớn). Lãi LS là phần VƯỢT lãi tiền gửi. Luôn báo thêm mức phí gấp đôi.

## Quyết định
Chọn một cách gộp có Sharpe sau phí của LS cao nhất ở TÌM, khóa, rồi mở KIỂM một lần. Hai giả thuyết, Holm: **H1** LS sau phí > 0; **H2** LO hơn danh mục 50 công ty lớn sau phí (Sharpe của phần chênh). p một phía bằng block bootstrap 21 phiên.
- Đạt nếu Holm p < 0,05 và vẫn dương ở phí gấp đôi: được đề xuất.
- Không đạt: danh mục 50 công ty lớn giữ nguyên; LS và LO chỉ chạy giả lập để chấm bằng dữ liệu mới.
Ghi mọi bản vào `experiments.csv`. Sharpe LS trên 1,0 thì phải dò lỗi nhìn trước tương lai rồi mới được báo.

## M4. Chạy hằng ngày
`run.py daily`: kéo giá mới, đo rủi ro, phân rã lãi lỗ, định giá sổ giả lập, xuất trang. Sổ thành tích chỉ thêm; mỗi dòng chứa mã băm của dòng trước, sửa dòng cũ là phát hiện được. Đăng ký chạy tự động với Windows là việc tự làm riêng.

## Lệch so với luật (ghi sau khi chạy)
Luật cho mở KIỂM một lần; thực tế mở **hai lần**. Lượt 1 dùng giá điều chỉnh để so mức giá và khối lượng giữa các mã, làm lộ các lần tách cổ phiếu xảy ra về sau. Lỗi được tìm thấy khi đã xem kết quả KIỂM lượt 1. Chỉ sửa công thức tín hiệu, không đổi luật, giới hạn hay cách chọn; chạy lại từ TÌM, vẫn khóa C5. Kết quả lượt 1 ở `report/lab/m/lan_1/`. Cả hai lượt ghi vào `experiments.csv` (20 bản).
