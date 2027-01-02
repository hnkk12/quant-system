# Phương án mô hình cho đợt F0 (đăng ký trước khi chạy)
Viết sau khi thấy công thức gốc thua mốc, trước khi chạy bất kỳ phương án nào dưới đây. Chỉ dùng dữ liệu trước 2024-12-24. Tham số lấy mức phổ biến trong nghiên cứu, mỗi phương án một bộ, không dò lưới. Thêm phương án khác thì ghi thêm dòng kèm giờ và lý do trước khi chạy, và vẫn tính vào tổng số lần thử.

**Stocks** (mốc: S&P 500 tính cổ tức; tham chiếu thêm: chia đều toàn bộ thành viên)
- S1. Biến động thấp: 50 mã biến động 12 tháng thấp nhất. Lý do: cổ phiếu ít biến động thường bị trả giá thấp hơn so với rủi ro.
- S2. Đà tăng có lọc thị trường: đà tăng 12-1, 50 mã, chuyển tiền mặt khi S&P 500 dưới trung bình 200 ngày. Lý do: đà tăng hay gãy trong thị trường giảm.
- S3. Chất lượng thuần: ROE và biên FCF, 50 mã. Lý do: bỏ định giá, thành phần yếu suốt giai đoạn này; ghi rõ đây là lý do nhìn lại.
- S4. Giữ chỉ số, chuyển tiền mặt (lãi rf) khi dưới trung bình 200 ngày, xét hàng tháng. Lý do: không chọn mã, chỉ giảm rủi ro.
- S5. Công thức gốc với 50 mã. Lý do: 15 mã quá ít nên nhiễu riêng từng mã lớn.
- S6. Mô hình ML tốt nhất của bước 9.

**Crypto** (mốc: BTC)
- C1. BTC khi trên trung bình 200 ngày, ngược lại tiền mặt, xét hàng tuần.
- C2. BTC và ETH chia đều, mỗi coin có bộ lọc 200 ngày riêng.
- C3. Top 10 theo thanh khoản, mỗi coin giữ khi trên trung bình 200 ngày, tỷ trọng nghịch đảo biến động, biến động mục tiêu 40%.
- C4. BTC với biến động mục tiêu 40%, không đòn bẩy.

**Phối hợp** (mốc: 60% S&P 500, 40% tiền mặt; và S&P 500)
- P1. 80% chỉ số, 10% BTC, 10% tiền mặt, cân lại hàng quý.
- P2. Bản stocks tốt nhất và bản crypto tốt nhất, chia theo rủi ro.

Không dùng "đảo chiều crypto" (mua coin yếu nhất) chỉ vì IC đang âm: đó là lật dấu theo kết quả vừa thấy, dễ khớp quá mức.

**Quy tắc chọn, chốt trước:** mỗi thị trường chọn phương án có Sharpe sau phí cao nhất trong số có max drawdown không tệ hơn mốc và vẫn hơn mốc khi chi phí gấp đôi. Báo khoảng tin cậy bootstrap của chênh lệch Sharpe, Deflated Sharpe tính mọi lần thử, và PBO. Nếu không đạt thì kết luận "giữ mốc", vẫn đưa phương án tốt nhất vào holdout để kiểm, ghi rõ là không có bằng chứng hơn mốc.

## Chi tiết bổ sung (ghi TRƯỚC khi chạy bất kỳ phương án nào)
Chung:
- Tiền mặt (kể cả tiền chờ thanh toán) nhận lãi rf mỗi ngày (factors.rf; crypto đổi 252 sang 365 ngày). Giả định: gửi tiền mặt được đúng lãi phi rủi ro, không phí.
- Sharpe, bootstrap, Deflated Sharpe, PBO tính trên lợi suất vượt rf.
- Giai đoạn so: stocks từ tín hiệu 31/12/2019 (ML cần train >= 4 năm, đặc trưng từ 01/2015) đến 23/12/2024; phối hợp cùng khoảng stocks; crypto từ tín hiệu 30/04/2018. Stocks không ML có thêm bảng 2015-2024 chỉ để tham khảo.
- Phương án mới (S1-S4, C1-C4) dựng tỷ trọng trực tiếp, không chỉnh beta, không vùng đệm.

Stocks:
- S1: biến động = độ lệch chuẩn lợi suất ngày 252 phiên; 50 mã, chia đều, trần ngành 30%, cân hàng quý.
- S2: đà tăng 12-1, 50 mã, chia đều, trần ngành 30%, cân hàng THÁNG; S&P 500 TR đóng cửa dưới trung bình 200 phiên thì toàn tiền mặt.
- S3: điểm = thành phần chất lượng của công thức gốc (trung bình z của ROE, biên FCF, đã trung hòa ngành và vốn hóa); 50 mã, chia đều, trần ngành 30%, cân hàng quý.
- S4: S&P 500 TR, xét cuối tháng.
- S5: build_weights cách chia đều, n_holdings 50, buffer_rank 83 (giữ tỷ lệ 25/15), giới hạn mục 7 như công thức gốc.
- S6: Ridge hoặc LightGBM, chia đều 15 mã (đúng cách xây của công thức); lấy mô hình có Sharpe ngoài mẫu cao hơn ở cách chia đều. Việc chọn này nhìn kết quả ngoài mẫu nên cả hai đều ghi là lần thử.

Crypto:
- C1, C2: xét cuối tuần (Chủ nhật UTC). C2 mỗi coin 50%, coin dưới MA200 thì phần đó là tiền mặt.
- C3: vũ trụ top 10 theo giá trị giao dịch (vũ trụ hiện có lấy top_n rồi cắt 10), cân hàng tháng; nghịch đảo biến động 365 ngày trên cả 10, coin dưới MA200 để tiền mặt; trần 20%/coin; co theo biến động mục tiêu 40% (hiệp phương sai Ledoit-Wolf).
- C4: cân hàng tuần; tỷ trọng = min(1, 40% / biến động 30 ngày quy năm).

Phối hợp:
- Gộp đường vốn các phần trên lịch phiên stocks, cân lại cuối quý; phí cân lại = giá trị chuyển x (nửa spread + hoa hồng + phí bán) của thị trường tương ứng; bỏ qua impact và độ trễ một phiên (xấp xỉ). Tiền mặt nhận rf.
- P2: tỷ trọng tỷ lệ nghịch biến động 252 phiên của hai đường vốn tính tới ngày cân; chưa đủ 60 phiên thì 50/50. "Bản tốt nhất" = phương án được chọn theo quy tắc; không có thì phương án Sharpe cao nhất.
- Mốc 60/40: gộp S&P 500 TR và tiền mặt cùng cách.

Quy tắc và thống kê:
- "Max drawdown không tệ hơn mốc": mốc stocks S&P 500 TR, crypto BTC, phối hợp 60/40. "Vẫn hơn mốc khi chi phí gấp đôi" = Sharpe ở chi phí gấp đôi cao hơn Sharpe mốc ở chi phí gấp đôi.
- Số lần thử của Deflated Sharpe = mọi dòng experiments.csv của cùng nhóm (kể cả ML và độ bền). PBO tính trên mọi phương án của nhóm (gồm công thức gốc, Ridge, LightGBM).

ML (bước 9):
- Đặc trưng = hạng phần trăm cắt ngang mỗi ngày; nhãn = hạng trong ngành của lợi nhuận 3 tháng tới. Khối test năm Y = tín hiệu từ 31/12/(Y-1) đến 30/11/Y, Y = 2020..2024; train: nhãn kết thúc trước ngày tín hiệu đầu khối ít nhất 3 tháng.
- 16 bộ tham số: Ridge alpha {1, 10, 100, 1000}; LightGBM num_leaves {7, 15, 31} x learning_rate {0.02, 0.05} x min_child_samples {200, 1000}, 200 cây. Mỗi năm chọn bằng rank IC trung bình trên 12 tháng cuối của tập train (fit lại phần trước đó, cùng khoảng đệm).

## Đăng ký bổ sung sau vòng đánh giá G1 (trước khi chạy)
Hai phương án, đăng ký sau khi đã thấy kết quả đợt đầu, nên mang tính nhìn lại nhiều hơn; vẫn tính vào tổng số lần thử. Không thêm phương án nào nữa sau hai phương án này.
- **S7. LightGBM không nghiêng theo quy mô:** bỏ `adv` khỏi đặc trưng, mọi đặc trưng và nhãn trung hòa theo log vốn hóa trong từng ngày; còn lại y hệt bản đang chọn (nghịch đảo biến động, 15 mã, cùng cách chọn tham số). Lý do: G1-14 cho thấy điểm số nghiêng về công ty khổng lồ; cần biết bỏ phần đó đi thì còn khả năng chọn mã không.
- **P3. Danh mục thực dụng:** 60% S&P 500, 10% C2, 30% tiền mặt, cân lại hàng quý. Mốc: 60% S&P 500, 40% tiền mặt. Lý do: P1 và P2 mang nhiều rủi ro hơn hẳn mốc nên so không công bằng; P3 giữ nguyên phần cổ phiếu.
- **Tham chiếu, không phải phương án:** 15 mã ADV cao nhất. Không được chọn dù kết quả ra sao, vì chỉ biết đến nó sau khi thấy kết quả.
- Quy tắc chọn giữ nguyên. Mọi phương án stocks chạy lại sau khi sửa G1-03 và G1-04; sổ ghi rõ là chạy lại do sửa lỗi, không tính thêm lần thử nhưng giữ số cũ để đối chiếu.
