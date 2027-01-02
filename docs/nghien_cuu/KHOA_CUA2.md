# Bản khóa tham số cho cửa 2 (chờ duyệt)
Kết quả mọi bản: report/quant_q1_{B,C,D,E}.csv.
Muốn duyệt: thêm một dòng bắt đầu bằng chữ DUYỆT rồi dấu hai chấm (code từ chối chạy nếu thiếu dòng này).

## Tám bản (mỗi bản chạy đúng một lần)
| bản | hash | tham số | cửa 2 |
|---|---|---|---|
| B-3ed6cf48be | 3ed6cf48be | xu hướng 1,3,6,12 tháng; cỡ theo biến động mục tiêu 10%, cửa sổ 20 phiên; bỏ UUP | 2015-2019 |
| B-66d4c38c60 | 66d4c38c60 | xu hướng 1,3,6,12 tháng; mục tiêu 15%, cửa sổ 60; bỏ UUP | 2015-2019 |
| C-4ff24e7776 | 4ff24e7776 | đóng góp rủi ro bằng nhau, cửa sổ 252, lọc 12 tháng; bỏ UUP | 2015-2019 |
| C-7396bc1c99 | 7396bc1c99 | nghịch đảo biến động 60 phiên, lọc 200 ngày; bỏ UUP và SHY | 2015-2019 |
| D-a607219872 | a607219872 | 10 coin thanh khoản nhất; xu hướng 7-180 ngày; mục tiêu biến động 40%, cửa sổ 30 | 2022-23/12/2024 |
| D-d34892a5a7 | d34892a5a7 | 20 coin; xu hướng 90,180 ngày; mục tiêu 20%, cửa sổ 30 | 2022-23/12/2024 |
| E-ea80b09082 | ea80b09082 | LightGBM 7 lá, mua tài sản dự đoán dương; mọi tài sản | 2015-2019 |
| E-91ccfc8871 | 91ccfc8871 | LightGBM 15 lá, như trên | 2015-2019 |

Cách chọn (chốt trong code trước khi chạy): trong 10 bản Sharpe cao nhất mỗi họ ở cửa 1, lấy bản đạt nhiều mục 1-4 nhất rồi Sharpe cao nhất; bản thứ hai phải khác kiểu.

## Cố định ở mọi cửa
- Khớp ở close phiên sau tín hiệu; phí ETF ~3,1 bps, coin 15 bps mỗi đơn vị giao dịch (không tính trượt theo khối lượng); phí x2; trễ thêm 5 phiên. Tiền mặt hưởng rf (French). Chỉ mua, không đòn bẩy.
- Mốc: 60% SPY + 40% IEF cân hàng tháng; crypto là mua giữ BTC.
- Mục 2: cửa sổ 3 năm trượt từng tháng, >= 65%. Mục 3: >= 75% bản lân cận (khác đúng một tham số). Mục 4: bỏ từng tài sản và bỏ năm hơn mốc nhất.
- Mục 5: Deflated Sharpe >= 0,95 (ngưỡng tự đặt, đề bài không ghi); PBO < 0,3 tính trên cả họ ở CỬA 1, không chạy thêm bản nào ở cửa 2/3.
- Cửa 3 (2020-23/12/2024) chỉ cho bản qua mục 1 ở cửa 2; sẽ có KHOA_CUA3.md riêng.

## Cần biết trước khi duyệt
1. PBO cửa 1: B 0,53; C 0,40; D 0,63; E 0,59, đều trên 0,3. Theo quy tắc đang chốt, KHÔNG bản nào có thể được gắn "ổn định" (mục 5), dù qua các mục khác. PBO cao một phần vì các bản trong họ rất giống nhau, nhưng tôi không đổi ngưỡng hay cách tính sau khi đã thấy số.
2. D: DSR 0,91 (< 0,95) và khoảng chênh Sharpe so BTC chứa 0 rộng (-0,57..+0,91); cửa 1 chỉ 3,7 năm.
3. Đoạn 1993-2006 dùng quỹ tương hỗ thay ETF; Sharpe đoạn ETF thật (2007-2014) của B, C vẫn khoảng 0,95-1,07 so mốc 0,58.
4. Sharpe cao của B, C đi kèm lãi thấp (khoảng 6-7,5%/năm, giảm sâu 5-7%): hơn mốc về lãi trên rủi ro, không phải về tiền.
5. Đoạn 2015-2019 chưa bị mô hình nào của dự án nhìn trên ETF; crypto 2022-2024 đã bị nhìn ở vòng trước (bằng chứng yếu hơn).

## Quyết định duyệt (trước khi cửa 2 chạy)
DUYỆT: đúng 8 bản trong bảng, mỗi bản một lần.
- Đã tính lại độc lập B-3ed6cf48be ở cửa 1: Sharpe 1,03 (báo 1,06), giảm sâu 5,2%, 60/40 0,55. Khớp.
- **Giữ nguyên mục 5** (PBO < 0,3, DSR >= 0,95). Không đổi ngưỡng sau khi thấy số. Bản qua mục 1-4 mà trượt PBO được gọi là "qua kiểm, chưa đạt ổn định", không được gọi "ổn định".
- Báo thêm ở cửa 2 (chỉ để hiểu, không dùng để cứu bản trượt):
  a. **Danh mục tĩnh cùng tỷ trọng trung bình** của chính bản đó ở cửa 1 (B, C, E). Chiến lược không hơn bản tĩnh thì xu hướng không đóng góp, chỉ là giữ nhiều trái phiếu.
  b. Lãi/năm và lãi khi đưa về cùng biến động với mốc (có trả lãi vay rf + 1%), để không nhầm Sharpe cao với lãi nhiều.
  c. Họ D: coin ngừng giao dịch khi đang giữ thì mất thêm 50% và 100% ở ngày cuối; nêu số lần xảy ra.
  d. Trung vị Sharpe của các bản lân cận đã chạy cho mục 3, không chỉ bản được khóa.
- Lưu ý khi diễn giải: 1993-2014 lãi suất giảm dài nên trái phiếu thuận; giá quỹ HYG, EFA, EEM thay thế có độ trễ, làm xu hướng đẹp hơn thật. Năm 2022 ở cửa 3 là phép thử quan trọng.
