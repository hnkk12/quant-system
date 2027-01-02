# Hợp đồng dữ liệu V2
Thư mục: `<QF_DATA_DIR>/processed/stocks_v2/`. Bảng cũ `processed/stocks/` giữ nguyên, không đụng.
Trạng thái: **SẴN SÀNG**.

## Bảng
| file | cột |
|---|---|
| features_new.parquet | date, symbol, 12 đặc trưng dưới đây |
| prices.parquet | date, symbol, open, high, low, close, adj_close, volume (như `stocks/prices`) |
| benchmark.parquet | như prices, `^SP500TR` |
| membership.parquet | symbol, start_date, end_date, sector |
| splits.parquet | date, symbol, ratio |
| fundamentals.parquet | symbol, period_end, filed, field, value (như `stocks/fundamentals`) |
| issuers.parquet | symbol, cik, issuer |

## features_new
`date` = phiên giao dịch cuối của mỗi tháng (lịch của `^SP500TR`). Dòng: mọi mã là thành viên S&P 500 tại `date` và có giá tại `date`.
Khóa (date, symbol). Chỉ dùng hồ sơ có ngày nộp **< date**; giá tới close của `date`. Thiếu = NaN, không lấp.

| cột | nghĩa |
|---|---|
| ins_buyers_90, ins_buyers_180 | số người nội bộ khác nhau có mua thị trường mở (Form 4, mã P) trong 90/180 ngày theo ngày nộp |
| ins_sellers_90, ins_sellers_180 | như trên, bán (mã S) |
| ins_net_mcap_90, ins_net_mcap_180 | (giá trị mua P − giá trị bán S) / vốn hóa tại date |
| ins_officer_buy_90, ins_officer_buy_180 | 1 nếu có lãnh đạo cấp cao (CEO, CFO, COO, President, Chairman) mua, ngược lại 0 |
| sue_eps | (EPS quý − EPS cùng quý năm trước) / độ lệch chuẩn của hiệu đó trong 8 quý trước (tối thiểu 4) |
| sue_rev | như trên, doanh thu |
| ann_ret | lợi suất mã trừ lợi suất S&P 500, từ close phiên trước tới close phiên sau công bố 8-K mục 2.02; lấy lần gần nhất mà phiên sau đã đóng cửa ở hoặc trước date (công bố sát date thì dùng lần trước) |
| days_since_ann | số ngày lịch từ lần công bố 8-K 2.02 gần nhất tới date |

Ngoài phạm vi phủ của nguồn (vd. quý insider chưa có ZIP) cột là NaN, không phải 0. Trong phạm vi phủ mà không có giao dịch thì là 0.

## Độ phủ và cách dùng (cổ phiếu)
Phần trăm mã thành viên tại cuối tháng (bình quân năm); file `coverage.csv`.

| năm | có giá | có chỉ tiêu | dùng làm test |
|---|---|---|---|
| 2006 | 57,6% | 0% | không |
| 2007 | 60,4% | 0% | không |
| 2008 | 63,3% | 0% | không |
| 2009 | 65,8% | 22,1% | không |
| 2010 | 67,7% | 60,3% | không |
| 2011 | 69,2% | 69,3% | không |
| 2012 | 71,7% | 71,7% | không |
| 2013 | 74,2% | 74,2% | không |
| 2014 | 76,0% | 76,7% | không |
| 2015 | 77,8% | 78,8% | không (dưới 80%) |
| 2016 | 81,6% | 82,1% | được |
| 2017 | 84,8% | 84,8% | được |
| 2018 | 86,8% | 86,8% | được |
| 2019 | 89,1% | 89,4% | được |
| 2020 | 91,1% | 91,4% | được |
| 2021 | 92,1% | 92,6% | được |
| 2022 | 93,4% | 93,9% | được |
| 2023 | 95,0% | 95,7% | được |
| 2024 | 96,0% | 96,7% | được |
| 2025-2026 | 97-98% | 98-99% | holdout: cấm tính hiệu suất |

- **Đoạn trước 2020 dùng làm test: 2016-2019.** Trước đó chỉ để học (có thiên lệch sống sót nặng, đặc biệt 2006-2012: mã phá sản, bị mua lại thiếu giá).
- Đặc trưng: insider từ 2006; sue từ cuối 2010 (XBRL từ 2009, cần 5 thay đổi theo năm); ann_ret, days_since_ann từ 2006; `ins_net_mcap_*` cần vốn hóa nên từ 2009.
- sue_eps, sue_rev bị chặn ở ±20 (giả định). Dùng 10-Q/10-K (ngày nộp), không dùng số trong thông cáo 8-K, nên SUE biết muộn hơn công bố vài ngày.
- ins_*: cửa sổ (date−w, date) theo ngày nộp; giao dịch đơn lẻ trên 25% vốn hóa không tính vào ins_net_mcap (ghi sai số lượng); giá Form 4 lệch hơn 3 lần close thì thay bằng close. Giá trong bộ dữ liệu SEC làm tròn 2 chữ số. NaN sau 01/10/2026 (ZIP phủ tới 30/09/2026) và với mã không có CIK.
- **Bán khống: KHÔNG có cột.** File FINRA miễn phí sớm nhất tìm được là kỳ 29/12/2017 (các ngày thử từ 2014 tới 15/12/2017 trả 403), không đạt điều kiện phủ từ 2017 trở về trước.
- `features_new.parquet` và các bảng khác gồm cả đoạn từ 24/12/2024: **ai dùng bảng thì tự cắt**.
- `membership` có mã hậu tố `-OLD` (công ty cũ trùng mã với công ty sau, không có giá). `sector` thiếu từ Wikipedia được suy từ mã SIC (giả định).
- File phụ: `eps.parquet`, `announcements.parquet` (8-K 2.02), `insider_trades.parquet`, `no_price.csv` (mã không có giá + lý do), `price_check.csv`.
- `fundamentals.parquet`: từ kỳ 2007; phần 2016 trở đi khớp 100% bảng cũ (207.273 dòng).

## Đa tài sản (ETF, FRED): `<QF_DATA_DIR>/processed/multi/` (SẴN SÀNG)
Sinh bằng `python -m data.multi`. Dữ liệu gồm cả đoạn holdout: **ai dùng bảng thì tự cắt `date < 2024-12-24`**.

`prices.parquet`: date, symbol, open, high, low, close, adj_close, volume, source. Khóa (date, symbol).
- `symbol` = tài sản; `source` = mã Yahoo thực của dòng. `adj_close` gồm cổ tức; dùng nó cho lợi suất.
- `source != symbol` là **thay thế** trước khi ETF ra đời (nối theo lợi suất, open=high=low=close=adj_close, volume=0):
  SPY←VFINX (1980), IWM←NAESX (1980), EFA←VGTSX (1996), EEM←VEIEX (1994), VNQ←VGSIX (1996), SHY←VFISX (1991), IEF←VFITX (1991),
  TLT←VUSTX (1986), TIP←VIPSX (2000), LQD←VFICX (1993, trái phiếu công ty trung hạn, ETF thì dài hơn), HYG←VWEHX (1980),
  GLD←GC=F (2000, hợp đồng tương lai nối, không trừ phí quỹ), DBC←PCRIX (2002, khác chỉ số hàng hóa), UUP←DX-Y.NYB (1980, chỉ số giá, không có lãi tiền gửi).
- Quỹ tương hỗ có phí và chênh lệch giao dịch khác ETF; kết quả trên đoạn thay thế cần báo riêng.
- Kiểm nguồn thứ hai (Nasdaq, 2017-2023, `raw/nasdaq_check/`): close SPY, IEF, TLT, GLD, EEM, HYG, DBC khớp (lệch tối đa 0,07%). Đoạn thay thế CHƯA đối chiếu nguồn thứ hai.

`macro.parquet`: date (ngày quan sát), series, value, available. **Tại ngày t chỉ dùng `available < t`.** Đơn vị như FRED (%, VIX điểm, DTWEXBGS chỉ số).
series: DGS3MO, DGS2, DGS5, DGS10, DGS30, DFF, DFII10, T10YIE, T10Y2Y, T10Y3M, BAA10Y, AAA10Y (chênh lệch tín dụng), VIXCLS, DTWEXBGS.
`available` = ngày quan sát + 1 ngày làm việc (VIX: cùng ngày; DTWEXBGS: +6, công bố theo tuần). Là giả định theo lịch công bố, không tính ngày lễ. Không lấy CPI, thất nghiệp vì bị sửa lại sau công bố. DGS10, VIXCLS đã so với ^TNX, ^VIX.

## Họ G: danh mục French và ETF nhân tố, `<QF_DATA_DIR>/processed/multi/` (SẴN SÀNG)
Sinh bằng `python -m data.french`. Gồm cả đoạn từ 24/12/2024: **ai dùng bảng thì tự cắt**.

`french_portfolios.parquet`: date, table, portfolio, freq, ret. Khóa (table, portfolio, date). `ret` thập phân (đã chia 100), đã bỏ -99.99/-999; chỉ phần tỷ trọng vốn hóa; lợi suất tổng gồm cổ tức, chưa trừ phí.
| table | freq | portfolio dùng cho rổ lớn | từ |
|---|---|---|---|
| bm | D | BIG HiBM | 07/1926 |
| op | D | BIG HiOP | 07/1963 |
| inv | D | BIG LoINV (đầu tư thận trọng) | 07/1963 |
| mom | D | BIG HiPRIOR | 11/1926 |
| var (5x5) | **M** (date = ngày cuối tháng dương lịch) | BIG LoVAR = nhóm vốn hóa lớn nhất, biến động thấp nhất | 07/1963 |
| market | D | mkt (= Mkt-RF + RF), rf | 07/1926 |
- **Không có bản ngày cho danh mục biến động** (thử 3 tên file đều 404): G2, G6 phải tính ở tần suất tháng cho rổ này, hoặc chia đều lợi suất tháng.
- Dữ liệu tới 30/10/2026. Thư viện được dựng lại mỗi lần cập nhật CRSP, số quá khứ có thể đổi nhẹ. Bản đã tải ở `raw/french_v2/`.

`etf_factor.parquet`: cùng cột với `multi/prices.parquet` (dùng `adj_close`). SPY, RSP, MTUM (04/2013), QUAL (07/2013), VLUE (04/2013), USMV, SCHD (10/2011), IWD, IVE (2000), SPHQ (12/2005), SPLV (05/2011), PDP (03/2007).
- Kiểm: tương quan tháng trước 12/2024: mkt~SPY 0,99; HiPRIOR~MTUM 0,96; HiOP~QUAL 0,98; HiBM~VLUE 0,93; LoVAR~USMV 0,91. close MTUM, USMV, RSP khớp Nasdaq 2017-2023.
