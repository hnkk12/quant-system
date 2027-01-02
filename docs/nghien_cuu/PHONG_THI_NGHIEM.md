# Phòng thí nghiệm L (đăng ký TRƯỚC khi chạy)
Mục tiêu: kiểm thật kỹ danh mục đang dùng bằng số liệu, xác suất thống kê và máy học, backtest nhiều lần, đối chiếu tài liệu bên ngoài.

Đã thử 352 bản, không bản nào thắng S&P 500 có ý nghĩa. Thử tiếp trên cùng dữ liệu 2011-2024 chỉ tìm ra bản ăn may. Vì vậy vòng này dựa vào ba thứ mới: **dữ liệu chưa đụng tới** (cổ phiếu lớn ngoài Mỹ; Mỹ trước 2005 theo nhóm quy mô; Open Source Asset Pricing), **mô hình chưa thử** (học sâu trên GPU), và **kiểm thử chính cỗ máy tìm kiếm** (dữ liệu giả có và không có tín hiệu).

## Luật cứng
1. Không tính hiệu suất chiến lược nào từ 24/12/2024 trở đi, ở MỌI thị trường. Dữ liệu tháng thì dừng ở 30/11/2024. Không chạy `run.py holdout`.
2. Tín hiệu chỉ dùng thứ đã biết tại ngày đó (dùng `filed`, `available`, không dùng `period_end`). Giao dịch ở close phiên sau; lãi bắt đầu tính từ phiên kế tiếp.
3. Chọn bản tốt nhất CHỈ bằng đoạn TÌM. Đoạn KIỂM mở một lần cho đúng các bản đã khóa. Không sửa rồi mở lại.
4. Mọi cấu hình đã chạy, kể cả bản hỏng, ghi vào `report/lab/<phần>/trials.csv` (cột: name, config, window, sharpe, cagr, max_drawdown, ghi_chu). KHÔNG ghi `experiments.csv`, gộp vào sau.
5. Sau phí: cổ phiếu Mỹ 10 bps mỗi đơn vị giao dịch, ngoài Mỹ 20 bps; báo thêm gấp đôi.
6. Kết quả xấu báo thẳng. Không bịa số; số nào trong báo cáo cũng phải có trong CSV.

## Bốn nhóm việc
### L1 `lich-su`: công ty lớn và nghiêng nhân tố, lịch sử dài và ngoài Mỹ
- L1a. **Đo**, không chọn: nhóm vốn hóa lớn nhất (thập phân vị ME lớn nhất, cân theo vốn hóa) so toàn thị trường, Mỹ 1926-11/2024; nhóm "Big" ở Developed ex US, Europe, Japan, Asia Pacific ex Japan 1990-11/2024. Báo CAGR, Sharpe, giảm sâu, xác suất thua thị trường theo kỳ 1, 3, 5, 10 năm, từng thập kỷ.
- L1b. **Nghiêng nhân tố trong nhóm cổ phiếu lớn** (chỉ mua). Đúng 8 bản: đà tăng; lợi nhuận cao; giá trị; đầu tư thận trọng; đà tăng + lợi nhuận; cả bốn chia đều; 50% thị trường + 50% (đà tăng + lợi nhuận); 50% thị trường + 50% cả bốn. TÌM: Mỹ 1963-2004. Chọn tối đa 2 bản. KIỂM 1: Mỹ 2005-11/2024 (đã bị nhìn một phần, bằng chứng yếu). KIỂM 2: bốn vùng ngoài Mỹ 1990-11/2024, so thị trường của chính vùng đó (chưa từng nhìn, bằng chứng chính). Vòng quay thật không có trong dữ liệu: giả định 300%/năm cho đà tăng, 100%/năm cho phần khác.
- L1c. ML trên danh mục nhân tố OSAP (bản cân theo vốn hóa, có lọc cổ phiếu nhỏ nếu nguồn có): factor momentum, Ridge, và mạng nơ-ron nhỏ chọn nhân tố nào chạy tháng sau. TÌM tới 1999, KIỂM 2000-11/2024. Chỉ để biết có gì dự báo được không; long-short nên không mua trực tiếp được.

### L2 `hoc-sau`: học sâu chọn cổ phiếu
Vũ trụ: S&P 500 đúng thời điểm, bảng `stocks_v2`. Mục tiêu: hạng lãi vượt trung vị ngành 1 tháng và 3 tháng. Cuốn chiếu, có khoảng trống bằng độ dài mục tiêu. TÌM: dự đoán 2011-2017. KIỂM: 2018-23/12/2024.
- Mô hình: Ridge (mốc), LightGBM, MLP 3 lớp kiểu Gu-Kelly-Xiu, GRU, TCN, Transformer nhỏ trên chuỗi lãi ngày, và trung bình cộng các mô hình. Mỗi mô hình sâu tối thiểu 5 seed, báo độ lệch giữa các seed. Tối đa 4 cấu hình mỗi loại.
- Đánh giá: rank IC, t Newey-West, danh mục **50 công ty lớn nghiêng theo điểm** (tỷ trọng vốn hóa nhân hệ số, trần 10%) so với chính lõi 50 không nghiêng.
- Bắt buộc có hai phép thử giả: xáo điểm mục tiêu (IC phải về 0) và cài tín hiệu giả IC 0,03 (mô hình phải tìm ra).

### L3 `bien-dong`: thứ dự báo được, là rủi ro
- L3a. Biến động 22 phiên tới của S&P 500, của từng mã lớn và của lõi 50: HAR (đang dùng) so log-HAR, HAR có đòn bẩy (tách phiên giảm), HAR + VIX, GJR-GARCH, LightGBM, LSTM học chung nhiều mã, và trung bình các mô hình. Mốc là HAR. Thước đo QLIKE và kiểm định Diebold-Mariano. TÌM 2005-2017, KIỂM 2018-23/12/2024.
- L3b. **Phân phối lãi lỗ** của lõi 50 sau 1, 3, 12 tháng: ba cách (chuẩn; mô phỏng lịch sử lọc theo biến động FHS; bootstrap khối). Kiểm độ khớp: bao phủ 50/80/95%, Kupiec, Christoffersen, PIT. Chỉ cách đạt mới được lên web. Lãi kỳ vọng là GIẢ ĐỊNH phải nêu rõ, không phải dự báo.
- L3c. Dùng dự báo tốt nhất để giảm cổ phiếu khi biến động cao (mục tiêu 15%, 20%, không đòn bẩy): Sharpe, giảm sâu, lãi so giữ nguyên, trên S&P 500 từ 1990 (hoặc thị trường French từ 1926 với bản không cần VIX).

### L4 `kiem-thu`: người bắt lỗi
- L4a. Viết lại độc lập lõi 50 từ bảng gốc, KHÔNG dùng `evaluation/methods.py`, `portfolio/core.py`; khớp với 15,0%/năm hay không, lệch thì tìm vì sao.
- L4b. Độ bền của lõi 50: số mã {10, 20, 30, 50, 75, 100, 200, tất cả}, trần {không, 5, 10, 15, 20%}, chu kỳ {tháng, quý, nửa năm, năm}, **mọi ngày cân lệch 0-62 phiên**, phí {0, 10, 20, 50 bps}, trễ {0, 1, 5, 21 phiên}, ngày bắt đầu. Đây là vẽ bản đồ độ nhạy, KHÔNG phải để chọn ô đẹp nhất.
- L4c. Kiểm cỗ máy: chạy nguyên quy trình chọn trên thị trường giả không có tín hiệu (hoán vị) để biết bao nhiêu lần nó "tìm ra" chiến lược; White Reality Check / SPA, PBO, Deflated Sharpe trên mọi đường lãi đã lưu.
- L4d. **Phép tính sức mạnh**: muốn chứng minh hơn S&P 500 1%, 2%, 3%/năm với độ lệch bám của lõi 50 thì cần bao nhiêu năm.
- L4e. Soát dữ liệu: vốn hóa có nhìn trước không (ngày nộp hồ sơ, chia tách), mã rời sàn thiếu ảnh hưởng bao nhiêu, giá nhảy bất thường, trang Mua gì có số nào sai.
- Đợt 2: tính lại độc lập mọi bản được L1-L3 đề cử.

## Khi nào thay danh mục đang dùng (chốt trước)
Bản mới thay lõi 50 khi đủ hết: (1) chọn chỉ bằng đoạn TÌM; (2) hơn lõi 50 cả Sharpe lẫn CAGR ở đoạn KIỂM, giảm sâu không tệ hơn quá 2 điểm %; (3) p một phía của chênh Sharpe sau hiệu chỉnh Holm trên MỌI bản vào KIỂM dưới 0,10; (4) còn hơn khi phí gấp đôi, trễ 5 phiên và ở ít nhất 75% bản lân cận; (5) `kiem-thu` tính lại khớp. Đủ (1), (2), (4), (5) mà trượt (3): đưa vào **theo dõi giả lập** cạnh lõi 50, không thay. Không đủ: loại, ghi lý do.
Riêng dự báo biến động: thay HAR khi QLIKE thấp hơn ở cả TÌM và KIỂM và Diebold-Mariano p < 0,05 ở KIỂM.
