# Ví dụ tính tay

Số kỳ vọng trong `tests/test_engine.py` lấy từ các phép tính dưới đây. Phí trong ví dụ là số tròn để tính, không phải `costs.yaml`.
d0, d1, ... là các phiên liên tiếp. Giá không ghi adj thì `adj_close = close`.

## Ví dụ 1: stocks, phí, T+1 chặt (`buy_with_unsettled: false`)
Vốn 10.000. Hoa hồng 10 bps, nửa spread 10 bps, phí SEC (bán) 5 bps, TAF (bán) 0,01 USD/cp, impact 0, T+1.

| | d0 | d1 | d2 | d3 | d4 |
|---|---|---|---|---|---|
| A open / close | 100/100 | 100/110 | 110/110 | 110/110 | 110/110 |
| B open / close | 50/50 | 50/50 | 50/50 | 50/50 | 50/55 |

Tín hiệu: d0 = 100% A; d1 = 100% B.

1. **d1, mua A.** Muốn mua 10.000, chi phí 0,2% nên chỉ đủ tiền cho `N = 10000 / 1,002 = 9980,039920` (hụt 0,2% < 1% nên filled).
   qty = N/100 = 99,800399. Phí = 0,002 × N = 19,960080. Tiền = 0.
   Vốn cuối ngày = 99,800399 × 110 = **10978,043912**.
2. **d2, bán A ở 110.** N = 10978,043912.
   hoa hồng 10,978044; spread 10,978044; SEC = 5 bps × N = 5,489022; TAF = 99,800399 × 0,01 = 0,998004.
   tax = SEC + TAF = 6,487026. Tổng phí 28,443114. Thu về 10949,600798, chưa thanh toán.
   Lệnh mua B (10978,043912) chưa có tiền, chờ. Vốn = **10949,600798**.
3. **d3, tiền về, mua B ở 50.** N = 10949,600798 / 1,002 = **10927,745308** (hụt 0,46% nên filled).
   qty = 218,554906. Phí 21,855491. Vốn = 218,554906 × 50 = **10927,745308**.
4. **d4.** B đóng cửa 55: vốn = 218,554906 × 55 = **12020,519839**.

### 1b: `buy_with_unsettled: true` (mặc định)
Bước 1 như trên. Ở d2, ngay sau khi bán A, mua B bằng 10949,600798 chưa thanh toán: N = 10927,745308, qty 218,554906.
Vốn d2 = d3 = **10927,745308** (B đóng cửa 50), d4 = **12020,519839**. Tiền (gồm cả chờ thanh toán) = 0 từ d2.

## Ví dụ 2: impact căn bậc hai, trần 5% ADV
Vốn 10.000, thị trường `crypto_spot` (không T+1). Hoa hồng 10 bps, hệ số impact 0,1, spread 0, trần 5%.
Volume đặt sao cho `close × volume = 100.000` mọi ngày, nên ADV = 100.000.

| | d0 | d1 | d2 | d3 | d4 | d5 |
|---|---|---|---|---|---|---|
| open | 100 | 101 | 99,99 | 99,99 | 100 | 90 |
| close | 100 | 101 | 99,99 | 99,99 | 99,99 | 90 |

Tín hiệu: d3 = 100% X; d4 = toàn tiền mặt.

1. **Sigma tại d3:** lợi nhuận +1%, −1%, 0. Trung bình 0, `sigma = sqrt((0,0001 + 0,0001 + 0)/2) = 0,01`.
2. **d4, mua ở 100.** Muốn 10.000, trần 5% × 100.000 = 5.000, phần còn lại hủy (partial).
   impact = 5000 × 0,1 × 0,01 × sqrt(5000/100000) = 5 × sqrt(0,05) = **1,118034**. Hoa hồng 5.
   Tiền = 10000 − 5000 − 6,118034 = 4993,881966. qty = 50.
   Vốn cuối ngày = 4993,881966 + 50 × 99,99 = **9993,381966**.
3. **Sigma tại d4:** +1%, −1%, 0, 0 → `sqrt(0,0002/3)`.
4. **d5, bán 50 ở 90.** N = 4500, dưới trần (5.000).
   impact = 4500 × 0,1 × sqrt(0,0002/3) × sqrt(0,045) = 450 × sqrt(0,000003) = **0,779423**. Hoa hồng 4,5.
   Tiền = 4993,881966 + 4500 − 5,279423 = **9488,602543**.

## Ví dụ 3: chi phí 0
Vốn 1.000; d0 chọn 50% A, 25% B. A close 10, 12, 15, 15; B 20, 20, 10, 30 (open = close).
d1 mua 500 USD A ở 12, 250 USD B ở 20, còn 250.
Vốn: d1 = 1000; d2 = 250 + 500/12 × 15 + 12,5 × 10 = 1000; d3 = 250 + 625 + 12,5 × 30 = 1250.

## Ví dụ 4: futures long 2x, funding rồi thanh lý
Vốn 1.000, tỷ trọng 0,5, đòn bẩy 2, phí giao dịch 0, ký quỹ duy trì 1%, phí thanh lý 50 bps.
1. Mua ở open 100: danh nghĩa 0,5 × 2 × 1000 = 1.000, qty 10, ký quỹ 500; tiền tự do 500.
2. Funding 08:00 +1%: long trả 10 × 100 × 0,01 = 10, ký quỹ còn 490. Close 110: vốn = 500 + 490 + 10 × 10 = **1090**.
3. Low ngày sau 50: giá thanh lý = (10 × 100 − 490) / (10 × 0,99) = **51,515152**. Còn lại 1% × 10 × 51,515152 = 5,151515;
   phí 0,5% × 515,151515 = 2,575758; thu về 2,575758. Vốn = **502,575758**.

## Ví dụ 5: futures short 1x
Vốn 1.000, tỷ trọng −0,5: qty −5 ở 100, ký quỹ 500. Funding +1% nên short nhận 5, ký quỹ 505. Close 90: vốn = **1055**.
High 250: giá thanh lý = (505 + 500) / (5 × 1,01) = 199,009901; còn lại 9,950495, phí 4,975248; vốn = **504,975248**.
