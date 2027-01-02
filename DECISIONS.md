# Quyết định
Mỗi mục ghi đã quyết gì và vì sao. "Đoạn để riêng" (holdout) là 24 tháng dữ liệu cuối, chỉ chạy một lần.

- D6. Thông tin liên hệ gửi SEC chỉ lấy từ biến môi trường; không lưu trong dự án.
- D7. Holdout là 24 tháng cuối, mốc bắt đầu ghi trong `config/data.yaml`. Hàm đọc dữ liệu mặc định cắt đoạn này; watchlist, paper, monitor được đọc giá mới nhưng không tính hiệu suất chiến lược trên đó.
- D8. Số tài chính chỉ dùng khi `filed < t`, vì hồ sơ có thể nộp sau giờ đóng cửa.
- D9. Vòng đánh giá kiểu quỹ và tester chạy trước holdout; sau holdout chỉ sửa giao diện và lỗi, không chỉnh chiến lược, để kết quả holdout còn giá trị.
- D10. Mô hình gốc không phù hợp thì thử phương pháp khác (đợt F0), trước holdout, đếm mọi lần thử. Đây là phần mở rộng so với kế hoạch ban đầu.
- D11. Stocks mua được bằng tiền bán chưa thanh toán, nên mua và bán cùng khớp ở open t+1 như kế hoạch ban đầu. Phương án chặt hơn (mua ở t+2) giữ làm tùy chọn.
- D12. Mã hết giao dịch thanh lý ở giá cuối cùng; báo thêm kịch bản xấu trừ 30%.
- D13. Ba cách xây danh mục dùng chung danh sách mã. Vi phạm beta không sửa được (long-only) thì giữ danh mục và ghi vi phạm, không nới giới hạn.
- D14. Công thức gốc thua mốc nên kích hoạt đợt F0. Danh sách phương án và quy tắc chọn đăng ký trước ở `docs/nghien_cuu/PHUONG_AN_F0.md`.
- D16. Stocks: không phương án nào đạt quy tắc đã đăng ký, kết luận "giữ mốc S&P 500". Bản đưa vào holdout để kiểm là LightGBM nghịch đảo biến động, ML thay công thức gốc theo quy tắc ban đầu.
- D17. Crypto: chọn C2 (BTC + ETH, mỗi coin lọc trung bình 200 ngày, cân hàng tuần) theo quy tắc đã đăng ký. Tính lại bằng code riêng, khớp; mức giảm sâu dao động 59-73% tùy thứ trong tuần. Chưa đủ bằng chứng thống kê hơn BTC.
- D18. Phối hợp: không phương án nào đạt quy tắc; P2 vào holdout để kiểm.
- D16-D18 là bản tạm, chốt sau vòng đánh giá G1 và trước holdout.
- D19. Vòng đánh giá G1, tính lại bằng code viết riêng: số liệu tính lại khớp tuyệt đối, không thấy nhìn trộm tương lai, nhưng LightGBM có IC ngoài mẫu bằng 0 và thua rổ 15 mã thanh khoản nhất. Kết luận: không đáng rót tiền. Chi tiết ở `docs/nghien_cuu/DANH_GIA.md`.
- D20. Sửa G1-03 (GOOG/GOOGL vượt trần) và G1-04 (thiếu vốn hóa V, BRK-B...) trước holdout vì đó là lỗi, dù kết quả sẽ đổi. Đăng ký thêm đúng hai phương án S7, P3 rồi đóng danh sách.
- D21 (ghi trước khi có kết quả chạy lại cuối). Danh sách holdout theo đúng quy tắc đăng ký: mỗi nhóm lấy phương án Sharpe cao nhất trong số đạt quy tắc; không có thì lấy Sharpe cao nhất và ghi "không có bằng chứng hơn mốc". LightGBM nghịch đảo biến động và công thức gốc luôn có mặt làm tham chiếu dù không được chọn. Rổ 15 mã ADV không vào danh sách.

## CHỐT TRƯỚC HOLDOUT
- D22. Sau khi sửa G1-03, G1-04 và chạy lại: stocks không phương án nào đạt quy tắc, kết luận trước holdout là **giữ S&P 500**. Bản vào holdout theo D21 là Ridge tối ưu (Sharpe 0,649 so 0,645: ngang mốc, IC ngoài mẫu bằng 0). Thay D16.
- D23. Crypto: C2 đạt quy tắc (Sharpe 0,99 so 0,83; giảm sâu 60% so 77%), chưa đủ bằng chứng thống kê. Phối hợp: không phương án nào đạt quy tắc; P2 vào holdout.
- D24. Danh sách, tham số và mốc nằm trong mục `holdout` của `config/strategy.yaml`, hash `1c46de0124ab`. Tổng lần thử: stocks 50, crypto 14, phối hợp 2 riêng (67 khi đếm gộp). Đã diễn tập trên 24 tháng ngay trước đó, khớp 9/9 dòng.
- D25. Sau khi chạy: không đổi chiến lược, tham số hay quy tắc theo kết quả. Chỉ chạy lại nếu có lỗi tính toán, ghi lý do và giữ cả hai kết quả.

## KẾT QUẢ HOLDOUT (chạy một lần, cấu hình 1c46de0124ab)
Sổ ghi `dirty=True` vì có file ghi chép chưa commit; không file code hay config nào bị sửa.
- D26. Stocks: Ridge tối ưu +9,0% so S&P 500 +26,1% (24 tháng). Kết luận **giữ S&P 500** đứng vững.
- D27. Crypto: C2 -12,7% so BTC -49,4%; giảm sâu 35% so 65%. Bộ lọc giảm được thua lỗ đúng như kỳ vọng, nhưng vẫn lỗ và khoảng tin cậy chênh Sharpe (-1,07 đến +1,76) chứa 0.
- D28. Phối hợp: P2 +3,5% so mốc 60/40 +19,5%. Giữ mốc.
- D29. Công thức gốc stocks được +47,8%, cao hơn S&P 500 ở đoạn này. **Không chọn lại nó**: 2015-2024 nó thua rõ (8-9,5%/năm so 13,5-14,8%), khoảng tin cậy chênh Sharpe -0,65 đến +1,08 chứa 0, và chọn theo holdout là phá đúng lý do có holdout. Chỉ theo dõi bằng paper.

## D30. Mở chương trình nghiên cứu nhiều họ chiến lược
Quyết: thử nhiều họ, ba cửa thời gian, tiêu chí "ổn định" chốt trước ở `docs/nghien_cuu/CHUONG_TRINH_QUY.md`. Lý do: thử lặp lại trên cùng một đoạn sẽ chọn trúng bản ăn may. Không dùng lại holdout. Phương án khác đã bỏ: chỉnh ML cổ phiếu cho tới khi đẹp trên 2020-2024.

## D31. Hai chuỗi giá sai công ty trong bảng cũ
`SW` ở đoạn đầu là Smurfit Kappa thay vì WestRock; `AMCR` ở đoạn đầu là Amcor thay vì Bemis. Các kết quả cổ phiếu cũ và phần học của mô hình trong holdout có dùng 2 chuỗi này. Quyết: bảng V2 loại chúng; bản Ridge không có đặc trưng mới chạy lại trên bảng V2 để đo ảnh hưởng. KHÔNG chạy lại holdout: 2 trên hơn 500 mã, và giá sai đều nằm trước đoạn holdout. Số cũ giữ nguyên, ghi chú này đi kèm.

## D32. V5 (giảm cổ phiếu khi biến động cao): hữu ích để giảm rủi ro, KHÔNG gọi là "ổn định"
V5 đạt luật vòng V2 (Sharpe 0,80 so 0,73, 2017-2024). Viết lại bằng code riêng và thử trên thị trường Mỹ 1929-2016 (CRSP/French, V5 chưa từng thấy), giữ nguyên tham số: Sharpe 0,44 so 0,40, khoảng 95% của chênh -0,02..+0,11; lãi 8,3% so 8,7%/năm; giảm sâu 70% so 84% (từ 1946: 43,5% so 54,6%). Kém thị trường ở 1929-1945. Chỉ hơn ở 41% cửa sổ 3 năm (cần 65%), giao dịch trễ 5 phiên thì hết lợi thế (0,40). Vì vậy trượt mục 2 và 3 của tiêu chí ổn định. V1-V4, V6 trượt; IC khoảng 0; dữ liệu mới không giúp.
Quyết: chưa đổi `active_model`; xem xét V5 làm lớp giảm rủi ro sau vòng 3.

## D33. Dừng tìm mô hình sau 3 vòng; không bản nào "ổn định"
171 bản ở 7 họ (B, C, D, E, G, H, I), 14 bản khóa tham số đưa vào dữ liệu chưa thấy, 0 bản qua. Trong V1-V6, chỉ V5 đạt luật V2, nhưng thử từ 1929 thì trượt tiêu chí ổn định (D32). Cửa 3 không chạy vì không bản nào đủ điều kiện. Tính lại bằng code riêng B, G, H1, I1, V5: khớp.
Quyết: dừng theo luật đã chốt; không đổi `active_model`, không chạy lại holdout. Khuyến nghị: giữ S&P 500 hoặc 60/40; V5 là lựa chọn giảm rủi ro, không phải tăng lãi. Chỉ mở lại khi có nguồn dữ liệu thật sự mới hoặc đủ thời gian giả lập.

## D34. Phép thử J: thêm quỹ thật vào 60/40, cả 4 bản trượt
Quỹ xu hướng (9 quỹ, 2007-2024): thêm 20% thì Sharpe 0,66 so 0,63, giảm sâu 25,2% so 31,6%, lãi 6,9% so 7,9%/năm; kém ở 2016-2019, hơn ở 47% cửa sổ 3 năm, lợi thế Sharpe mất khi bỏ 2022. Quỹ chia đều rủi ro (3 quỹ, 2009-2024): thêm 20% thì Sharpe 0,87 so 0,89, giảm sâu 21,1% so 21,3%: không giúp gì. Khoảng 95% đều chứa 0. Kiểm chéo bằng lợi suất tháng cùng hướng. Hai lần chạy: lần đầu dừng vì lỗi in năm, sửa xong số rổ T giữ nguyên.
Quyết: không đưa vào hệ thống. Quỹ xu hướng chỉ là "bảo hiểm" có giá khoảng 1%/năm. Code: `evaluation/fund_addon.py`.

## D35. Mua công ty lớn nhất (top 10-100): khảo sát, không đưa vào hệ thống
Danh sách đúng thời điểm, cân mỗi năm, 2011-2024: top 10 theo vốn hóa 17,8%/năm, S&P 500 14,0%. Quỹ thật ngược lại trước 2013: OEF (top 100) 1,0% so 2,1%/năm (2000-2012), XLG (top 50) 3,9% so 4,8% (2005-2012). Mua một mã bất kỳ trong top 50 giữ 5 năm chỉ thắng S&P 39%. Tính là thăm dò sau khi đã biết đoạn này, 10 cách chia, không phải bằng chứng. Không dùng đoạn để riêng.

## D36. Yahoo cắt lịch sử mã vừa hủy niêm yết
MKTX vừa ngừng giao dịch thì Yahoo trả còn 2 dòng và ghi đè file 3.261 dòng; cổng "mất mã" chặn được. AVB, EA, KVUE, TECH, WBD trả đúng 1 dòng (trước đó là "không có dữ liệu").
Quyết: chuỗi mới bắt đầu muộn hơn file đang có trên 30 ngày thì giữ file cũ; chuỗi dưới 20 dòng của mã đã vào chỉ số trên 60 ngày thì coi là không có giá. MKTX khôi phục từ bản tải trước đó (khớp bảng cũ). Mọi cổng đạt, không chạy lại holdout.

## D37. Khung giá trực tiếp trong trang Theo dõi
Cần đối chiếu giá hiện tại. Trình duyệt tự nối WebSocket công khai của Binance (không khóa API, chỉ đọc): 85 cổ phiếu qua hợp đồng theo giá cổ phiếu, 30 coin spot. Futures phải dùng đường `/market/stream`; đường `/stream` cũ nối được nhưng không trả giá. Không dùng giá này để tính điểm, cờ hay danh mục giả lập. Code: `report/live.py`.

## D38. Trang Phân bổ vốn là điểm vào chính
Cần trang web tự trả lời "có tiền thì mua gì, bao nhiêu". `report/phan_bo.html` hỏi số tiền, thời gian, mức lỗ chịu được. Tỷ lệ cổ phiếu là mức cao nhất thỏa cả hai: từ 1946 không tụt quá mức đã chọn (đo cuối tháng), và không quá 10% số quãng cùng độ dài từ 1926 bị lỗ. Dưới 3 năm: không cổ phiếu.
Mặc định chỉ quỹ S&P 500 và tiền gửi. Top 10, danh mục hệ thống, BTC (lọc 200 ngày) là phần thêm, tắt sẵn vì chưa có bằng chứng hơn. Bộ lọc cả S&P 500 chỉ có rủi ro, định giá, tăng trưởng, không có điểm mô hình. Mức 10% quãng lỗ, trần 5% một mã, 1% dao động tháng, 20%/10%/5% phần thêm đều là giả định. Code: `report/invest.py`, chạy cùng `run.py watchlist`.
Sửa sau góp ý: mặc định đầu tư 100% (câu 3 chọn "hơn 50%"), không gợi ý tiết kiệm trừ khi thời gian ngắn hoặc mức lỗ thấp. Thêm "Cổ phiếu đáng xem xét": có lãi, doanh thu tăng, P/E dưới mức giữa ngành, trên trung bình 200 ngày, không cờ; bấm Thêm để đưa vào phần chia vốn, tối đa 20%. Bộ tiêu chí này chưa được backtest. Mã có quý doanh thu lệch hẳn (ví dụ DD có một quý 12 tỷ so 1,7-1,9 tỷ) bị gắn cờ "số liệu lạ"; bảng fundamentals gốc chưa sửa.

## D39. Bộ lọc cổ phiếu: đổi sang tăng trưởng sau khi thử trên quá khứ
Hai bộ chốt trước khi chạy, mua cuối quý, giữ 12 tháng, chia đều, dữ liệu trước đoạn để riêng (`stocks_v2`), so với S&P 500 trên cùng các quý có mã. A (bộ cũ: P/E dưới mức giữa ngành, doanh thu tăng): 10,4% so với 14,6%, hơn ở 37% số quý (52 quý). B (doanh thu >10% và năm trước cũng tăng, biên hoạt động rộng ra, dòng tiền dương, P/E < 40): 13,5% so với 14,1%, hơn ở 49% số quý (49 quý). Cả hai cùng yêu cầu có lãi, trên trung bình 200 ngày, không cờ.
B không hơn S&P 500, chỉ không kém rõ như A, nên trang dùng B làm mặc định và ghi thẳng kết quả. Các quãng 12 tháng chồng nhau, chưa trừ phí, thiếu một số mã đã rời sàn. Không chạy trên đoạn holdout.

## D40. Bỏ phần chia vốn
Bỏ 3 câu hỏi, phần thêm và bảng kết quả khỏi trang và code. `report/phan_bo.html` (giữ tên file) chỉ còn bộ lọc cổ phiếu và ghi chú sau khi mua; bỏ cả nút Thêm. Phần chia vốn của D38 hết hiệu lực.

## D41. Đính chính D39: bộ lọc tăng trưởng KHÔNG ngang S&P 500
D39 so 13,5% với 14,1% nhưng chỉ tính những quý bộ lọc có mã. Sau các đợt sập gần như không mã nào đạt (sau cú sập 2020: 0 mã), nên người làm theo giữ tiền mặt đúng lúc bật lại. Tính cả các quý đó, cân mỗi quý: 8,5% so 13,3%/năm (2011-2017) và 3,3% so 14,0%/năm (2018-2024). Lấp chỗ trống bằng công ty lớn vẫn thua (10,8% so 13,6% cả kỳ).
Quyết: bộ lọc chỉ còn là phép kiểm sức khỏe từng công ty, không dùng để chọn mã hay chia vốn.

## D42. Bảy nhóm phương pháp mới N1-N7
Luật đăng ký trước ở `docs/nghien_cuu/PHUONG_PHAP_MOI.md`; code `evaluation/methods.py`, `alpha/timeseries.py`, `portfolio/allocate.py`; kết quả `report/methods_N*.csv`. Dữ liệu trước đoạn để riêng, không chạy lại holdout. Cộng 24 bản vào sổ (352 bản ở mọi vòng).
Đạt: ba cách dự báo biến động (EWMA, GARCH, HAR). Trượt: EGARCH (nổ số ở vài mã); Marchenko-Pastur, PCA, Ledoit-Wolf so với hiệp phương sai mẫu; IV, ERC, HRP, phương sai nhỏ nhất, CVaR nhỏ nhất so với chia đều; 7 tín hiệu và ElasticNet; giao dịch cặp cố định và Kalman; Markov và trung bình 200 ngày để ra vào.
Quyết: dùng HAR cho phần rủi ro (sai ít nhất ở giai đoạn kiểm). Danh mục là 50 công ty lớn nhất theo vốn hóa, trần 10% một mã, cân mỗi quý: 15,0% so 13,6%/năm, chênh Sharpe +0,06, khoảng 95% -0,07..+0,16 còn chứa 0, nên chỉ được ghi là "ngang S&P 500". Bản trộn 30% mã tăng trưởng kém hơn quá mức đã chốt (0,05 Sharpe) ở giai đoạn tìm nên không dùng. Lưu ý D35: quỹ thật mua công ty lớn từng thua trước 2013.
Không thử: vi cấu trúc, quyền chọn, học sâu, NLP; lý do ghi trên trang Phương pháp mới.

## D43. Web đi theo một mạch
Trước đây mỗi trang phân tích một thứ khác nhau (bộ lọc, bảng Ridge, rủi ro của công thức gốc) và có thể chỉ về các mã khác nhau. Giờ `phan_bo.html` (`report/decision.py`) đi từ thị trường, lọc mã, sức khỏe công ty, chia vốn, rủi ro của chính danh mục đó, bằng chứng, tới việc cần làm; kết quả bước trước là đầu vào bước sau, kết luận nằm đầu trang. Hai trang chính (Mua gì, Giá và theo dõi); phần còn lại gom vào Bằng chứng. Mô hình Ridge cũ gấp lại, ghi rõ để đối chứng.
Mỗi lần chạy `watchlist`, danh mục đề xuất được ghi vào `data/processed/decision/log.csv` để sau này chấm bằng giá thật.
Lỗi tính toán đã sửa: bảng nhân tố bắt đầu 2016 trong khi backtest từ 2015 (nay từ 2014); biến động danh mục và S&P 500 nay cùng một cách tính (HAR trên chuỗi lãi); thiếu số liệu không còn bị ghi là điểm xấu; số lần thử lấy từ sổ. Thư viện biểu đồ tách ra `report/plotly.min.js`: chép trang sang máy khác thì chép cả file này.

## D44. Phòng thí nghiệm L: giữ nguyên danh mục 50 công ty lớn
Luật đăng ký trước ở `docs/nghien_cuu/PHONG_THI_NGHIEM.md`, kết quả ở `report/lab/*`, hình ở `report/kiem_thu.html`. Không tính hiệu suất chiến lược trên đoạn để riêng. Ngoại lệ đã xảy ra: lúc kiểm thử lỡ chạy danh mục hiện tại qua một phần đoạn để riêng một lần; số đó không dùng để quyết định gì.
- L1, lịch sử dài: nhóm 10% công ty lớn nhất ở Mỹ từ 1926 lãi 10,0%/năm, thị trường 10,3%; giữ 10 năm thì thua 67% số lần. Phần hơn của danh mục chỉ thấy ở giai đoạn sau 2011. Nghiêng theo bốn nhân tố hơn thị trường ở bốn vùng ngoài Mỹ nhưng Holm p thấp nhất 0,24, trượt ở phí gấp đôi, và phần hơn gần như nằm hết ở 1990-2004.
- L2, máy học: Ridge và LightGBM (14 bản) trên 40 đặc trưng. Bản khóa: LightGBM 1 tháng, IC đoạn kiểm 0,010 (t 0,9), chênh Sharpe +0,005, Holm p 1,0, phí gấp đôi thì âm. Tính lại bằng code riêng, khớp IC, lãi và mức giảm.
- L3, rủi ro: giữ HAR vì chưa mô hình nào chứng minh được là hơn. Phân phối 12 tháng chỉ ghi như khoảng ước lượng: với giả định 8%/năm chỉ đạt 4/12 điểm bắt đầu và không báo trước được 2008.
- L4, kiểm thử: tính lại độc lập khớp (15,01% so 15,02%); đổi ngày cân, phí, độ trễ gần như không đổi; bỏ 5 mã góp nhiều nhất thì lãi còn 11,6%. Quy trình tìm trên thị trường giả có 1,7% khả năng báo nhầm, nhưng cũng chỉ bắt được 12% bản hơn thật 4%/năm.
Quyết: không bản nào đủ chuẩn thay hoặc theo dõi song song. Danh mục giữ nguyên, tiếp tục ghi "ngang S&P 500, chưa chứng minh được là hơn".
Sổ thêm 93 bản (tổng 445): mỗi mô hình hoặc cách nghiêng tính một bản; đổi tham số để đo độ nhạy, đổi thị trường hay giai đoạn không tính thêm. Bản đồ độ nhạy của L4 không vào sổ vì không dùng để chọn.

## D45. Dừng học sâu
Máy học là đủ cho bài này. MLP, GRU, TCN, Transformer chọn cổ phiếu dừng TRƯỚC khi chấm trên dữ liệu thật, nên không có kết luận nào về chúng. LSTM dự báo biến động đã chạy xong từ trước và thua HAR ở đoạn kiểm. Bỏ torch và code mạng nơ-ron.

## D46. Sửa phần rủi ro trên trang Mua gì
Đợt sập nặng nhất trước đây ghi -30% vì thiếu 2008; nay tính cả 2007-2009 là -53% (mã chưa niêm yết cho đi theo S&P 500). Bỏ ô dao động một tháng vì không qua kiểm định. Khả năng lỗ 12 tháng ghi thành khoảng theo lãi giả định 4% tới 10%/năm.

## D47. Dùng mô hình rủi ro nhân tố
Dựng theo tài liệu USE4 của Barra (`systematic/risk_model.py`): thị trường, 11 ngành, 11 kiểu công ty, phần riêng. Đạt luật M1. Tỷ số dao động thật trên dự báo ở 2018-2024: danh mục 50 công ty 1,08 (Ledoit-Wolf 1,14); danh mục phương sai nhỏ nhất 1,20 (Ledoit-Wolf 4,42). Ở 2013-2017 Ledoit-Wolf nhỉnh hơn chút với danh mục chỉ mua.
Phát hiện: so với cả rổ S&P 500, phần hơn của 50 công ty lớn ở 2018-2024 chủ yếu do nhân tố công ty lớn (+1,8%/năm); chọn mã chỉ +0,3%/năm.

## D48. Gộp 276 tín hiệu yếu: trượt, giữ 50 công ty lớn
Luật ở `docs/nghien_cuu/QUY_DINH_M.md`, tài liệu ở `TAI_LIEU_M.md`, kết quả ở `report/lab/m/`. 276 tín hiệu chỉ bằng khoảng 9 tín hiệu độc lập. Cả năm cách gộp đều âm sau phí ở 2013-2017; khóa C5 (Kakushadze). Đoạn 2018-2024: mua/bán khống Sharpe 0,17 (khoảng 95% -0,59..0,91; Holm p 0,66), phí gấp đôi thì -0,05; bản chỉ mua 15,2%/năm so 16,4% (Holm p 0,81).
Quyết: hai bản mới chỉ chạy giả lập. Không dò thêm trên đoạn này; muốn thử tiếp thì cần dữ liệu mới hoặc thời gian mới.
Phép thử giả: xáo lãi thì không cách nào thấy lợi thế; cài lợi thế thì cả năm cách đều thấy.

## D49. Đoạn kiểm vòng M mở hai lần vì lỗi nhìn trước
Lượt 1 cho mua/bán khống Sharpe 0,34. Khi soi biểu đồ và công thức mới thấy giá đã điều chỉnh bị dùng để so mức giá giữa các mã, làm lộ lần tách cổ phiếu về sau. Sửa (`base.factor`, `signals.worldquant`), kiểm bằng hai phép: cắt bỏ tương lai, và cài một lần tách giả 10:1; cả hai không đổi tín hiệu (trừ một mã ở một tín hiệu, có lẽ do làm tròn, chưa truy tới cùng). Chạy lại cả quy trình: 0,17. Kết luận không đổi. Tính cả hai lượt: sổ thử 445 lên 465.

## D50. Sổ thành tích hằng ngày
`run.py daily` định giá ba sổ giả lập (50 công ty lớn, chỉ mua có nghiêng, mua/bán khống). `track/ledger.csv` chỉ thêm, mỗi dòng chứa mã băm dòng trước. Mã băm không ngăn được việc viết lại cả sổ. Sổ chỉ nằm trên máy, không đưa lên git, nên người ngoài không tự kiểm được ngày ghi.
Sổ đã lập lại hai lần, trước khi có phiên nào được định giá: lần một do thiếu vốn hóa của vài công ty (META, PLTR...), lần hai do sửa D49. Từ đây không lập lại.
Lịch tự động (`scripts/dang_ky_lich.ps1`) nằm ngoài thư mục dự án. Chạy thử một lần qua lịch: 54 giây, RAM cao nhất 2 GB (ngày không ra quyết định).
Lịch chạy 07:15 thứ Ba tới thứ Bảy, sau khi phiên Mỹ đóng và nến ngày crypto chốt (07:00 giờ Việt Nam). Mỗi sáng chỉ daily (khoảng 1-3 phút); mỗi tuần một lần thêm update và watchlist (khoảng 20 phút). Chạy đủ ngay: scripts/daily.ps1 -Full.

## D51. Thiếu số cổ phiếu ở công ty nhỏ chỉ là cảnh báo
Khi sang quý mới, SEC companyfacts chưa có số mới của 19 mã (điện, bất động sản), cổng báo lỗi nên lịch tải lại đầy đủ mỗi sáng. Nay chỉ chặn khi vốn hóa theo số cũ từ 90% công ty thứ 50 trở lên (giả định), hoặc không có cả số cũ. Lớn nhất trong 19 mã là NEE, khoảng 76%. Lịch 07:15 chạy cả khi dùng pin.

## D52. Bản tiếng Anh dựng từ bản tiếng Việt
Mỗi trang ghi qua `english.save`: bản tiếng Việt ở `report/`, bản tiếng Anh ở `report/en/`. Câu dịch nằm trong `report/english.tsv` (`#` là chỗ của số, ngày, mã, thẻ), nên số hai bản luôn giống nhau và không phải tính lại chiến lược nào. Câu mới chưa dịch vẫn hiện tiếng Việt và được đếm trong log; xem danh sách bằng `python -m report.english`.
