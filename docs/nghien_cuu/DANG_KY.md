# Chi tiết V1-V6 chốt TRƯỚC khi chạy trên dữ liệu thật
Bổ sung những chỗ PHUONG_AN_V2 không nói rõ. Không đổi sau khi thấy kết quả.
- Học từ: tháng đầu có >= 80% mã trong vũ trụ có lợi nhuận/giá (`ep`). Đoạn test chung: từ ngày test đầu muộn nhất của mọi mô hình (V3 đệm 6 tháng), mọi phương án so trên cùng đoạn.
- Vũ trụ, đặc trưng cũ, lưới 16 bộ tham số, chọn theo 12 tháng cuối tập train: như alpha/ml.py. Đặc trưng mới đổi thành hạng cắt ngang như đặc trưng cũ.
- Nhãn: hạng trong ngành; V3 là trung bình ba hạng 1, 3, 6 tháng (thiếu một kỳ thì không có nhãn); đệm 6 tháng.
- V1-V3, V4 cân hàng quý; V5, V6 hàng tháng (V6 = danh mục V4 quý gần nhất x tỷ trọng HAR của tháng).
- V4: mốc = tỷ trọng vốn hóa các mã trong vũ trụ có vốn hóa; điểm = hạng V3 - 0,5; tối đa hóa điểm'lệch - 0,01*|đổi tỷ trọng| (mức phạt như bản tối ưu cũ); sqrt(a'Σa) <= 3% (Ledoit-Wolf 252 phiên), |a| <= 2%/mã, 5%/ngành; không áp trần 10%/mã và khoảng beta của risk.yaml.
- V5: HAR trên phương sai ngày (bình phương lợi suất S&P 500 TR), trung bình 1/5/22 phiên, đích 22 phiên tới, hồi quy cửa sổ mở rộng, tối thiểu 750 mẫu, chưa đủ thì tỷ trọng 1. Mức 15% theo đăng ký.
- Lãi tiền mặt và rf: file French đã tải (cả lịch sử), cắt trước 24/12/2024.
- IC: hạng Spearman hàng tháng giữa điểm và nhãn của chính mô hình; t Newey-West trễ = kỳ dài nhất - 1. V4, V6 dùng IC của V3.
- Trước 2020 / 2020-2024: cắt đường vốn chung tại phiên cuối 2019.
- Sổ lần thử: V1-V6, bản không đặc trưng mới, và từng bộ tham số (chia đều) đều ghi stage V2.

## Họ G (vòng 2), chốt TRƯỚC khi chạy cửa 1
- Rổ: ô BIG đặc tính tốt của bảng 2x3 ngày, tỷ trọng vốn hóa (BIG HiBM, BIG HiOP, BIG LoINV, BIG HiPRIOR).
- G2, G6 KHÔNG dựng: thư viện French chỉ có bảng biến động theo tháng. Chạy 4 bản: G1, G3, G4, G5.
- Phí: 10 bps mỗi đơn vị giao dịch giữa các rổ; trong rổ: vòng quay một chiều 100%/năm (đà tăng 300%) x 2 lượt x 10 bps + phí quỹ 0,15%/năm, trừ đều mỗi phiên. Phần thị trường (G3): chỉ phí quỹ 0,15%. Kịch bản x2 nhân đôi tất cả.
- Trái phiếu trung hạn: IEF (VFITX trước 07/2002); G5 và mốc 60/40 bắt đầu 1992. G1, G3, G4 bắt đầu 07/1964.
- Mốc cổ phiếu: thị trường CRSP của French tới 01/1993, sau đó SPY; không tính phí giữ (bất lợi cho chiến lược). Mốc 60/40 cân hàng tháng, phí ETF như vòng 1.
- Lân cận (mục 3): cân 1 và 6 tháng; G3 thị trường 40/60%; G4 cửa sổ 126/504; G5 cổ phiếu 50/70%. Mục 4: bỏ từng rổ (G3 thêm bỏ phần thị trường) và bỏ năm hơn mốc nhất.
- DSR: số lần thử = mọi dòng Q1, Q2 của mọi họ (cộng dồn hai vòng). PBO trên 4 bản G ở cửa 1, đoạn chung.
- Chọn tối đa 2 bản vào cửa 2: nhiều mục 1-4 nhất rồi chênh Sharpe so mốc; bản thứ hai phải khác nhóm (thuần cổ phiếu / có trái phiếu).

## Bổ sung trước khi chạy V1-V6
- Đoạn test không sớm hơn 2016 (trước đó bảng V2 phủ giá < 80%). Áp quy tắc "ngày test đầu muộn nhất" đã ghi: V3 (đệm 6 tháng) bắt đầu 12/2016, nên "trước 2020" là 2017-2019.
- D31: thêm một lần chạy Ridge đặc trưng cũ, học từ 01/2015 như vòng trước, trên bảng V2, đo từ 12/2019; ghi stage V2 tên D31_ridge_cu_tren_bang_v2.

## Họ H (vòng 3), chốt TRƯỚC khi chạy
- Cửa 1 từ 01/2020 (bảng futures/funding không có 2019).
- Funding trung bình 7 ngày quy năm (x365), quyết định ở close ngày t bằng funding tới t-1; bản trễ: t-2. Mở khi > rf + 5%, đóng khi < rf.
- H1/H2: mỗi coin nửa vốn. H3: 10 coin theo giá trị giao dịch spot 30 ngày, chốt cuối mỗi tháng, bỏ stablecoin/token cổ phiếu; chia đều cho coin đang mở, trần 20%.
- "Lệch quá 5%": giá trị chân spot lệch mục tiêu > 5% hoặc ký quỹ/danh nghĩa lệch 0,5 quá 0,05. Ký quỹ duy trì 1%, phí thanh lý 50 bps, sau thanh lý bán spot ở close.
- Hợp đồng volume 0 (đã ngừng, giá đứng): đóng cả hai chân theo giá spot, không tính funding.
- Sổ spot của coin đã đổi mã/ngừng: đóng theo giá cuối.
- k5: 90% (60/40 cân hàng ngày) + 10% chiến lược so 100% 60/40. Chọn tối đa 2 bản: nhiều tiêu chí nhất rồi Sharpe.

## Họ I (vòng 3), chốt TRƯỚC khi chạy
- Tín hiệu: phiên cuối mỗi tuần; chỉ hồ sơ nộp trước ngày đó; khớp ở phiên sau (bộ backtest cổ phiếu, phí mặc định).
- 50 mã, mỗi mã 2%, trần ngành 30% (15 mã); thiếu mã đủ điều kiện thì giữ tiền mặt. I2: trung bình hạng phần trăm ann_ret và sue_eps.
- Mốc: S&P 500 mua giữ, và chia đều mọi mã thành viên có giá (cân hàng tháng, cùng phí). Mục 1-4 phải đạt với CẢ HAI mốc. Trễ: 5 phiên (tín hiệu cuối đoạn không còn lịch thì bỏ).
- Lân cận: n = 30, 70; cửa sổ công bố 40, 90 ngày. Bỏ từng mã trong 5 mã lãi nhất.
