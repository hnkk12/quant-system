# L3 `bien-dong`: dự báo rủi ro

## Kết luận
1. **Giữ HAR.** Bản đề cử (log-HAR có đòn bẩy và biên độ ngày) tốt hơn HAR khoảng 20% ở TÌM nhưng thua ở KIỂM: QLIKE cao hơn 48% trên S&P 500, 30% trên lõi 50, 1% trên từng mã. Không họ nào đạt luật thay HAR sau Holm.
2. **Chỉ phân phối 12 tháng đạt kiểm định**, bằng bootstrap khối trên 10 năm gần nhất. Kỳ 1 và 3 tháng: không cách nào đạt cả ba mẫu.
3. **Giảm cổ phiếu khi biến động cao giảm được độ sâu, chưa chứng minh được Sharpe hơn.** Cả 64 lần chạy trên cả kỳ đều có khoảng 95% của chênh Sharpe chứa 0.

QLIKE là thước đo sai số dự báo phương sai, thấp là tốt, phạt nặng khi dự báo quá thấp.

## L3a. Biến động 22 phiên tới
Mẫu chung mọi mô hình. SPY và lõi 50 là một chuỗi mỗi ngày; cổ phiếu là 60 mã giao dịch nhiều nhất mỗi năm, gom trung bình theo ngày.
TÌM thực tế: SPY từ 2008, cổ phiếu từ 27/1/2009, lõi 50 từ 31/3/2011 (đăng ký ghi 2005, nhưng giá cổ phiếu bắt đầu 2005 và cần 750 mẫu học; bảng vốn hóa đủ từ cuối 2010). KIỂM: 2018 tới 23/12/2024, 1.734 ngày, 79 kỳ không chồng nhau.

| QLIKE | SPY TÌM | SPY KIỂM | Lõi 50 TÌM | Lõi 50 KIỂM | Mã TÌM | Mã KIỂM |
|---|---|---|---|---|---|---|
| HAR (mốc) | 0,342 | **0,434** | 0,328 | **0,446** | 0,292 | 0,353 |
| log-HAR + biên độ | 0,279 | 0,613 | 0,269 | 0,563 | 0,224 | 0,355 |
| HAR đòn bẩy (log, biên độ), **đề cử** | 0,281 | 0,642 | 0,266 | 0,579 | 0,225 | 0,355 |
| HAR + VIX (log, biên độ) | 0,282 | 0,561 | 0,266 | 0,536 | 0,224 | 0,350 |
| GJR-GARCH | 0,297 | 0,474 | 0,302 | 0,448 | 0,249 | 0,350 |
| LightGBM | 0,349 | 0,635 | 0,296 | 0,576 | 0,279 | 0,358 |
| LSTM (5 seed) | 0,353 | 0,543 | 0,268 | 0,525 | 0,267 | 0,332 |
| Trung bình cộng | 0,292 | 0,507 | 0,270 | 0,491 | 0,235 | **0,324** |

- **Luật thay HAR: không đạt.** Diebold-Mariano (kiểm định chênh sai số, Newey-West trễ 44) của bản đề cử ở KIỂM: p 0,23 (SPY), 0,22 (lõi 50), 0,95 (mã). HAR cũng không hơn có ý nghĩa.
- **Gần đạt nhất: trung bình cộng, chỉ cho từng mã.** QLIKE thấp hơn 8,2% ở KIỂM, p thô 0,043, bản không chồng nhau 0,015 (trung vị 22 điểm bắt đầu). Nó không phải bản đề cử và p sau Holm là 0,89 trên 21 phép thử, nên chỉ đáng theo dõi.
- **Vì sao đảo chiều (mô tả sau khi đã xem, không dùng để chọn lại):** tháng 2/2020 chi phối. QLIKE của SPY tháng đó là 15,5 với HAR và 30,0 với bản đề cử. Ngày 14/2/2020 HAR báo 13,9%/năm, bản đề cử 9,3%, thực tế 79%. Các bản log bám sát hơn lúc yên nên thiệt nặng khi có cú sốc: trung vị sai số thấp hơn HAR (SPY 0,114 so 0,165) nhưng trung bình cao hơn. Bỏ 1-3/2020 (trung bình theo tháng) thì SPY vẫn không khá hơn (0,284 so 0,255), còn từng mã khá hơn (0,219 so 0,259).
- Độ lệch QLIKE giữa 5 seed LSTM ở KIỂM: 0,050 (SPY), 0,051 (lõi 50), 0,021 (mã).
- Sàn 1e-6 của web và khoảng kẹp chung cho QLIKE HAR gần như bằng nhau.

## L3b. Phân phối lãi lỗ
Khóa bằng French 1931-2004 (CRPS): chuẩn = log-HAR trực tiếp; FHS = lãi cả kỳ chia biến động lúc đó; khối = khối 21 phiên, 10 năm gần nhất.
Đạt = không phép nào trong 9 phép thử bị bác sau Holm, ở cả ba mẫu. Số kỳ độc lập 1/3/12 tháng: lõi 50 164/54/13; French 2005-2024 238/79/19; French 1931-2024 1.169/389/97.

| Cách, kỳ | Lõi 50 | French 2005-24 | French 1931-24 | Kết quả |
|---|---|---|---|---|
| Khối, 1 tháng | đạt | trượt | trượt | không đạt |
| Khối, 3 tháng | đạt | đạt | trượt | không đạt |
| **Khối, 12 tháng** | đạt | đạt | đạt | **đạt** |
| FHS, 1 tháng | đạt | trượt | trượt | không đạt |
| FHS, 3 tháng | đạt | trượt | đạt | không đạt |
| FHS, 12 tháng | đạt | đạt | trượt | không đạt |
| Chuẩn, 1 tháng | trượt | đạt | trượt | không đạt |
| Chuẩn, 3 tháng | đạt | đạt | trượt | không đạt |
| **Chuẩn, 12 tháng** | đạt | đạt | đạt | **đạt** |

- **Bao phủ 50/80/95% của khối, 12 tháng:** lõi 50 69/85/92%, French 1931-2024 56/78/94%.
- **Khối ở 1 và 3 tháng** sai vì các lần vượt khoảng dồn cục lúc thị trường xấu (Christoffersen), không phải vì sai trung bình: French 1931-2024 bao phủ 80% là 77,8% và 79,7%.
- **Chọn khối cho web:** ở kỳ 12 tháng CRPS trên TÌM nhỉnh hơn chuẩn (0,11666 so 0,11669, gần như hòa). Trên lõi 50, bản chuẩn quá rộng: cả 13 kỳ đều nằm trong khoảng 80%.

Đuôi trái, khối, 12 tháng (dự báo so thực tế, kỳ không chồng nhau):

| | Lỗ > 10% | Lỗ > 20% |
|---|---|---|
| Lõi 50 (13 kỳ) | 11,0% so 0% | 3,5% so 0% |
| French 2005-2024 (19 kỳ) | 12,5% so 5,3% | 4,3% so 5,3% |
| French 1931-2024 (97 kỳ) | 14,4% so 13,4% | 6,0% so 3,1% |

**Lãi kỳ vọng là giả định.** Kiểm định chính dùng trung bình lịch sử biết tại ngày đó. Kết quả đạt của khối 12 tháng giữ với 8% và 10%/năm, **trượt với 6%** trên French 1931-2024. Mặc định của hàm là 8%.

## L3c. Giảm cổ phiếu khi dự báo biến động cao
Dự báo HAR, quyết cuối tháng, sau phí 10 bps. Trong ngoặc là giữ nguyên 100%.

| | Sharpe | Lãi/năm | Giảm sâu nhất | Chênh Sharpe, khoảng 95% |
|---|---|---|---|---|
| S&P 500 1990-2024, 15% | 0,54 (0,50) | 9,8% (10,5%) | 42% (55%) | +0,04 [-0,04; 0,11] |
| S&P 500 1990-2024, 20% | 0,53 (0,50) | 10,5% (10,5%) | 47% (55%) | +0,03 [-0,03; 0,09] |
| Mỹ 1930-2024, 15% | 0,49 (0,45) | 9,2% (9,9%) | 65% (80%) | +0,05 [-0,02; 0,11] |
| Mỹ 1930-2024, 20% | 0,48 (0,45) | 9,7% (9,9%) | 74% (80%) | +0,03 [-0,01; 0,07] |

- **Tách phần canh thời điểm:** giữ cố định 89,7% cổ phiếu (bằng trung bình của bản 15%) cho S&P 500 lãi 9,9%/năm, giảm sâu 51%. Lợi ích riêng của việc canh là bớt khoảng 9 điểm % giảm sâu, không thêm lãi.
- **2018-2024:** bản 15% lãi 11,7% so 14,0%/năm, Sharpe 0,65 so 0,65, giảm sâu 24% so 34%.
- Bản đề cử L3a có số đẹp hơn (Sharpe 0,62 so 0,54, 2005-2024) nhưng được chọn bằng chính 2005-2017; khoảng 95% vẫn chứa 0.
- Phí 20 bps, trễ 5 phiên và quyết mỗi ngày: Sharpe vẫn nhỉnh hơn giữ nguyên, mọi khoảng đều chứa 0.

## Cấu hình khóa để tính lại
- **Web, biến động:** giữ `portfolio.har`, không đổi.
- **Web, phân phối:** `lab.bien_dong.outlook(returns, date, mean=0.08)`: `block_10y`, khối 21 phiên, 2.520 phiên cuối, 10.000 mẫu, seed 0. `returns` là lãi ngày của tỷ trọng hiện tại áp lên lịch sử (`lab.bien_dong_l3a.held`). Cột `dat` là False ở kỳ 1 và 3 tháng: theo luật thì không đưa lên web.
- `khoa_l3a.json`, `khoa_l3b.json` ghi bản khóa và giờ khóa, trước khi mở KIỂM. Luật chi tiết ở đầu từng file `lab/bien_dong_*.py`. Thứ tự chạy: `bien_dong_l3a tim`, `bien_dong_lstm tim`, `l3a khoa`, `l3a kiem`, `bien_dong_lstm kiem`, `l3a cham`, `bien_dong_l3b tim`, `l3b kiem`, `bien_dong_l3c`, `bien_dong_so`.

## Điều chưa chắc
- **12 tháng "đạt" là bằng chứng yếu trên lõi 50.** Với 13 kỳ, bao phủ 80% thật sự có thể từ 62% tới 92% mà Kupiec không bác. Sức nặng nằm ở 97 kỳ French, trong đó phần lớn (1931-2004) đã dùng để chọn bản, và đó là toàn thị trường chứ không phải lõi 50.
- KIỂM của L3a chỉ có một cú sốc lớn (2020), nên thứ hạng trung bình phụ thuộc nhiều vào một tháng.
- French 2005-2024, SPY và lõi 50 chồng lên nhau về thời gian, không phải ba bằng chứng độc lập.
- 121 mã đã rời S&P 500 không có giá: rủi ro từng mã có thể bị đo thấp.
- Biên độ ngày của lõi 50 là số suy ra từ SPY (không có giá cao/thấp của danh mục). SPY trước 29/1/1993 là quỹ VFINX.

## File
`qlike_tim.csv`, `qlike_kiem.csv`, `qlike_kiem_phu.csv`, `qlike_theo_thang.csv`, `sp500_du_bao.csv` (biến động năm, dự báo và thực tế), `lstm_seed.csv`, `bao_phu_tim.csv`, `bao_phu.csv`, `pit.csv`, `vi_du_outlook.csv` (lõi 50 tính tới 23/12/2024), `l3c.csv`, `l3c_lai_ngay_*.csv`, `l3c_lai_thang_*.csv`, `trials.csv` (402 dòng).

## Nguồn (chỉ đọc tóm tắt, không đọc toàn văn)
- [Audrino và Chassot, HARd to Beat](https://arxiv.org/abs/2406.08041): HAR khớp đúng cách không thua ML trên 1.455 cổ phiếu; cùng hướng với kết quả ở đây.
- [Crisóstomo và Couso, Financial density forecasts](https://arxiv.org/abs/1801.08007): so mật độ dự báo, GJR-FHS ổn định nhất trong nhóm dùng lịch sử. Ở đây FHS kiểu GJR kém nhất ở kỳ 12 tháng trên French 1931-2004 nên không được khóa.
- [Cederburg và cộng sự, On the performance of volatility-managed portfolios](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117): chỉ thấy qua kết quả tìm kiếm; danh mục chỉnh theo biến động không hơn bản gốc một cách có hệ thống.
