# Chương trình nghiên cứu kiểu quỹ (trước khi chạy)
Mục tiêu: thử nhiều họ chiến lược, thử đi thử lại trên quy mô lớn, cho tới khi có mô hình thật sự ổn định hoặc đủ căn cứ để dừng.

Thay giới hạn "tối đa 6, không thêm" của PHUONG_AN_V2 bằng quy trình dưới. V1-V6 giữ nguyên định nghĩa, thuộc họ A và B0. Mọi luật cứng khác (điểm thời gian, không đụng holdout, dữ liệu miễn phí, không lệnh thật) giữ nguyên.

## Ba cửa thời gian
| Cửa | Đoạn | Được làm gì |
|---|---|---|
| 1. Tìm tòi | từ đầu dữ liệu tới 31/12/2014 (crypto: tới 31/12/2021) | thử thoải mái, quy mô lớn; MỌI lần chạy ghi sổ `experiments.csv` stage `Q1` |
| 2. Kiểm | 2015-2019 (crypto: 2022-23/12/2024) | mỗi họ tối đa 2 bản, khóa tham số, chạy MỘT lần, stage `Q2` |
| 3. Xác nhận | 2020-23/12/2024 | chỉ bản qua cửa 2, chạy MỘT lần, stage `Q3` |
Trượt cửa 2 hoặc 3 thì bỏ bản đó, không chỉnh rồi chạy lại cùng cửa. Ý tưởng mới phải quay lại cửa 1 và tính thêm vào số lần thử. Cổ phiếu không đủ dữ liệu trước 2015 thì học cuốn chiếu và ghi rõ cửa nào thực sự có. Đoạn 2020-2024 và crypto 2022-2024 đã bị nhìn ở các vòng trước: ghi rõ là bằng chứng yếu hơn. Từ 24/12/2024: cấm tính hiệu suất; cửa cuối cùng là giao dịch giả lập từ nay về sau.

## Các họ
- A. Chọn cổ phiếu ML với dữ liệu mới (V1-V4).
- B. Đa tài sản theo xu hướng: ETF cổ phiếu Mỹ, ngoài Mỹ, mới nổi, trái phiếu ngắn/trung/dài, TIPS, tín dụng, vàng, hàng hóa, bất động sản, USD. Trung bình tín hiệu nhiều độ dài (1, 3, 6, 12 tháng), chỉnh theo biến động. Chỉ mua, không đòn bẩy; bản long/short chỉ báo tham khảo. B0 là V5.
- C. Phân bổ cân bằng rủi ro trên cùng ETF, có và không có lọc xu hướng.
- D. Crypto theo xu hướng nhiều độ dài trên rổ coin thanh khoản cao, có biến động mục tiêu.
- E. ML gộp nhiều tài sản: học chung trên mọi ETF từ đặc trưng xu hướng, biến động, lãi suất, đường cong lợi suất (FRED, có tính độ trễ công bố).
- F. Ghép các họ qua cửa 2: chia đều rủi ro, không tối ưu theo lợi nhuận quá khứ; crypto tối đa 10% vốn.

## Thế nào là "ổn định" (chốt trước)
Đạt khi đủ hết, sau phí:
1. Sharpe cao hơn mốc ở cửa 2 và cửa 3, giảm sâu không tệ hơn mốc. Mốc: cổ phiếu là S&P 500; đa tài sản và bản ghép là 60% S&P 500, 40% trái phiếu trung hạn, báo kèm S&P 500; crypto là BTC.
2. Hơn mốc ở ít nhất 65% cửa sổ 3 năm cuốn chiếu.
3. Vẫn hơn khi phí gấp đôi, khi giao dịch trễ 5 phiên, và khi đổi tham số lân cận (ít nhất 75% bản lân cận vẫn hơn mốc).
4. Không phụ thuộc một nguồn: bỏ từng tài sản hoặc từng năm tốt nhất thì vẫn hơn mốc.
5. Deflated Sharpe tính MỌI lần thử của họ, và PBO dưới 0,3.
6. Báo khoảng tin cậy. Khoảng chênh lệch còn chứa 0 thì phải ghi "chưa chắc chắn" dù qua các mục trên.

## Khi nào dừng
Đạt thì đưa vào giả lập. Hết 3 vòng tìm tòi mà không họ nào đạt thì dừng và báo thẳng: tiếp tục thử trên cùng dữ liệu chỉ tạo ra mô hình ăn may.

# Vòng 2 (đăng ký trước khi tải và chạy)
**Bài học vòng 1:** 162 bản, 8 bản vào cửa 2, trượt cả 8 (tính lại bằng code riêng B-3ed6cf48be: Sharpe 0,38, 60/40 0,96, khớp). Bật/tắt theo xu hướng còn thua giữ tĩnh cùng tỷ trọng. Vì vậy vòng 2 KHÔNG canh thời điểm; luôn ở trong thị trường, chỉ đổi **giữ cổ phiếu nào**. Cửa 2 đã bị vòng 1 dùng 8 lần: số lần thử cộng dồn qua các vòng.

## Họ G: rổ cổ phiếu lớn theo nhân tố
Dữ liệu: danh mục của thư viện Kenneth French (gốc CRSP, có cả mã đã hủy niêm yết), lợi suất ngày, tỷ trọng vốn hóa, từ 07/1963. Dùng ô "Big" có đặc tính tốt của các bảng 2x3 quy mô × (giá trị, lợi nhuận, đầu tư, đà tăng) và nhóm vốn hóa lớn, biến động thấp nếu có bảng ngày.
- G1. Chia đều 4 rổ lớn: giá trị, lợi nhuận cao, đầu tư thận trọng, đà tăng; cân hàng quý.
- G2. G1 thêm rổ biến động thấp.
- G3. 50% thị trường + 50% G1.
- G4. Như G1, chia theo nghịch đảo biến động 252 phiên.
- G5. 60% G1 + 40% trái phiếu trung hạn (mốc 60/40).
- G6. 60% G2 + 40% trái phiếu trung hạn (mốc 60/40).
Đúng 6 bản, không thêm. Lấy đủ 4-5 nhân tố đã công bố, KHÔNG chọn nhân tố theo kết quả: đã biết trước giá trị yếu ở 2015-2020 nên bỏ nó ra là gian lận.
Phí: 10 bps mỗi đơn vị giao dịch, vòng quay bên trong rổ giả định 100%/năm (đà tăng 300%/năm) cộng 0,15%/năm phí quỹ; báo thêm gấp đôi. Mốc cổ phiếu: S&P 500 tính cổ tức (trước khi có ETF: thị trường CRSP của French, ghi rõ).
Cửa 1 tới 31/12/2014, cửa 2 2015-2019, cửa 3 2020-23/12/2024 như cũ. Cửa 2 tối đa 2 bản.

## Thực thi được không
Danh mục French không mua được trực tiếp. Nếu qua cửa 2, kiểm bằng ETF thật cùng ý tưởng (MTUM, QUAL, VLUE, USMV, SCHD, RSP hoặc tương đương) từ ngày có ETF, mức lệch so với rổ French phải báo. ETF làm không ra thì coi như trượt.

Tiêu chí "ổn định" giữ nguyên toàn bộ.

# Vòng 3, vòng cuối (đăng ký trước khi có kết quả V1-V6 và trước khi chạy)
**Bài học vòng 2:** G4 và G5 trượt cửa 2 (0,74 so 0,81; 0,90 so 0,97; tính lại bằng code riêng khớp). Bản ETF không chạy vì bản French trượt mục 1. Không họ nào "luôn cầm cổ phiếu hoặc trái phiếu" hơn được mốc ở 2015-2019. Vòng 3 tìm nguồn lãi KHÁC HẲN thị trường.

## Họ H: ăn phí funding crypto, không đoán giá
Mua coin spot, bán khống hợp đồng vĩnh viễn cùng số lượng. Vốn 1,5 cho mỗi 1 danh nghĩa (1 spot, 0,5 ký quỹ), ký quỹ không hưởng lãi, cân lại hàng ngày nếu lệch quá 5%.
- H1. BTC, ETH chia đều, luôn mở.
- H2. Như H1, chỉ mở khi funding trung bình 7 ngày quy năm > lãi rf + 5%; đóng khi < rf.
- H3. 10 coin thanh khoản nhất tại thời điểm, luật mở/đóng như H2, chia đều, trần 20%/coin.
Phí: spot 15 bps, futures 10 bps mỗi đơn vị; thanh lý theo giá cao nhất trong ngày; tính cả chênh giá spot và hợp đồng. Cửa 1: 09/2019-31/12/2021. Cửa 2: 2022-23/12/2024 (chưa từng xem funding như một chiến lược; tối đa 2 bản). Không có cửa 3: ghi rõ là thiếu.
**Tiêu chí riêng vì mốc là tiền gửi (chốt trước):** lãi vượt rf dương với khoảng 95% không chứa 0; Sharpe > 1; giảm sâu < 10%; vẫn dương khi phí gấp đôi và khi trễ một ngày; thêm 10% vốn vào 60/40 làm Sharpe tăng. Bắt buộc báo kịch bản sàn sập: mất toàn bộ ký quỹ và mất toàn bộ vốn trên sàn, cần bao nhiêu năm lãi để bù.

## Họ I: sau công bố kết quả kinh doanh (giữ vài tuần)
Mỗi thứ Sáu chọn 50 mã S&P 500 có điểm cao nhất trong số đã công bố trong 60 ngày qua, chia đều, trần ngành 30%.
- I1. Điểm = `ann_ret`. - I2. Trung bình hạng của `ann_ret` và `sue_eps`.
Cửa 1: 2007-2015 (dữ liệu thiếu mã rời sàn, chỉ để tìm lỗi). Cửa 2: 2016-2019. Cửa 3: 2020-23/12/2024. Mốc S&P 500, báo kèm **chia đều mọi mã trong vũ trụ** để loại phần đẹp do thiếu mã; phải hơn cả hai. Vòng quay cao nên phí x2 là bắt buộc.

Đúng 5 bản. Sau vòng này không mở thêm trên cùng dữ liệu, trừ khi có nguồn dữ liệu thật sự mới. Bản nào qua thì ghép theo họ F.

# Phép thử bổ sung J: thêm quỹ thật vào 60/40 (đăng ký trước khi tải)
Dữ liệu mới: lợi suất thật, đã trừ phí, của quỹ mà người thường mua được. Khác các vòng trước: đo **phần bổ sung** cho 60/40, không bắt thắng khi đứng một mình.
- Rổ T (theo xu hướng, có bán khống): RYMFX, AQMIX, AMFAX, ABYIX, PQTIX, EBSIX, LFMIX, DBMF, KMLM. Chia đều các quỹ đang có giá, cân cuối quý; quỹ mới vào từ quý sau khi có đủ 60 phiên.
- Rổ R (chia đều rủi ro): AQRIX, ABRYX, RPAR. Cùng luật.
- Đúng 4 bản: 90% (60/40) + 10% T; 80% + 20% T; 90% + 10% R; 80% + 20% R. Mốc: 60% SPY + 40% IEF. Cân quý, 5 bps mỗi đơn vị giao dịch.
- Đoạn: từ khi có quỹ đầu tiên tới 2015-12; 2016-2019; 2020-23/12/2024. Từ 24/12/2024: cấm, nên không xét ALLW.
- **Đạt** khi: Sharpe hơn mốc ở cả ba đoạn; giảm sâu cả kỳ không tệ hơn mốc; hơn mốc ở >= 65% cửa sổ 3 năm; bỏ từng quỹ, bỏ năm hơn mốc nhất vẫn hơn. Khoảng 95% của chênh Sharpe chứa 0 thì ghi "chưa chắc chắn".
- Thiên lệch biết trước: chỉ có quỹ còn Yahoo giữ giá (quỹ đã đóng thiếu); danh sách lập theo trí nhớ, không phải toàn bộ ngành. Mã không tải được thì bỏ, không thay mã khác.
