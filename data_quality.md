# Chất lượng dữ liệu

Sinh bởi `run.py update`. Số liệu gồm cả đoạn holdout (chỉ kiểm dữ liệu, không tính hiệu suất).

## Kết quả cổng
| cổng | kết quả |
|---|---|
| trùng khóa | ĐẠT |
| giá âm/0/thiếu | ĐẠT |
| nhảy giá | ĐẠT |
| ngày hổng | ĐẠT |
| độ phủ tài chính | ĐẠT |
| vốn hóa | ĐẠT |
| số cổ phiếu nhảy | ĐẠT |
| thiếu vốn hóa | KHÔNG ĐẠT (19) |

Lỗi còn lại (tối đa 50):

| gate | table | symbol | date | detail |
|---|---|---|---|---|
| thiếu vốn hóa | fundamentals | AEP | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | CNP | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | D | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | DLR | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | DTE | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | DUK | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | ETR | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | EVRG | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | EXC | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | FE | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | FRT | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | LNT | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | MAA | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | NEE | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | PLD | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | PPL | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | REG | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | SO | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |
| thiếu vốn hóa | fundamentals | SRE | 2026-12-31 00:00:00 | có giá nhưng không có số cổ phiếu còn mới |

## Bảng dữ liệu
| bảng | dòng | mã | khoảng |
|---|---|---|---|
| stocks_prices | 1872664 | 600 | 2014-01-02 → 2026-12-31 |
| stocks_benchmark | 3269 | 1 | 2014-01-02 → 2026-12-31 |
| fundamentals | 243609 | 600 | 2014-01-07 → 2026-12-30 |
| issuers | 630 | 600 |  |
| membership | 727 | 721 |  |
| splits | 219 | 162 | 2014-01-22 → 2026-12-07 |
| crypto_spot | 385393 | 209 | 2017-08-17 → 2026-12-31 |
| crypto_futures | 321214 | 197 | 2020-01-01 → 2026-12-31 |
| funding | 1112299 | 197 | 2020-01-01 → 2026-11-30 |
| stock_perps | 15890 | 85 | 2026-01-28 → 2026-12-31 |
| stock_perps_funding | 40218 | 85 | 2026-01-27 → 2026-11-30 |
| factors | 3227 |  | 2014-01-02 → 2026-10-30 |

## Độ phủ giá stocks theo năm

| năm | mã thành viên | mã thiếu giá (ít nhất 1 phiên) | phủ mã-phiên |
|---|---|---|---|
| 2016 | 530 | 107 | 81.7% |
| 2017 | 530 | 88 | 84.9% |
| 2018 | 528 | 76 | 86.9% |
| 2019 | 526 | 59 | 89.3% |
| 2020 | 521 | 49 | 91.3% |
| 2021 | 524 | 46 | 92.3% |
| 2022 | 522 | 38 | 93.6% |
| 2023 | 518 | 29 | 95.2% |
| 2024 | 519 | 21 | 96.1% |
| 2025 | 522 | 16 | 97.3% |
| 2026 | 526 | 9 | 98.9% |

## Mã không lấy được giá (thiên lệch sống sót)

121 mã từng là thành viên từ 2016-01-01 không có giá dùng được. Phần lớn đã bị mua lại, phá sản hoặc hủy niêm yết. Ảnh hưởng: vũ trụ backtest thiếu chúng, nhiều nhất ở các năm đầu (xem bảng trên). Mã phá sản (ví dụ FRC, SIVB, SBNY) vắng mặt làm kết quả đẹp hơn thực tế; mã bị mua lại với giá cao vắng mặt làm ngược lại. Không ước lượng được cỡ sai lệch ròng bằng dữ liệu miễn phí, nên so sánh với mốc phải đọc theo hướng lạc quan.

- **Yahoo chỉ còn vài dòng giá sau khi hủy niêm yết** (5): AVB, EA, KVUE, TECH, WBD
- **Yahoo không có dữ liệu** (94): ABMD, AET, AGN, ALXN, ANDV, ARG, ATVI, BCR, BRCM, BXLT, CA, CCE, CELG, CERN, CHK, COL, CPGX, CTLT, CTRA, CTXS, CVC, CXO, DAY, DFS, DISCA, DISCK, DISH, DNB, DO, DPS, DRE, ENDP, ESRX, ESV, ETFC, EVHC, FL, FLIR, FRC, FTR, GAS, GGP, GMCR, HAR, HBI, HES, HOLX, HOT, IPG, JNPR, JWN, K, KSU, LLL, LLTC, LM, LVLT, MJN, MNK, MON, MRO, MXIM, NBL, NLSN, PBCT, PCP, PDCO, PXD, RAI, RHT, RTN, SCG, SEE, SIVB, SNI, SRCL, STJ, SWN, TFCF, TFCFA, TIF, TSS, TWC, TWTR, TWX, VAR, VIAB, WBA, WCG, WFM, XEC, XL, XLNX, YHOO
- **mã bị công ty khác dùng lại (giá không trùng thời gian thành viên)** (22): ADT, AES, ANSS, APC, BBBY, CAM, CMA, CSRA, EMC, INFO, LEG, NFX, OGN, PCL, POM, QRVO, SBNY, SE, SPLS, STI, TE, TGNA

## Độ phủ tài chính (thấp nhất trong năm, trên thành viên có giá)

Cổng ≥ 80% áp cho net_income, equity, shares_outstanding, revenue, cfo, capex. gross_profit và operating_income chỉ báo cáo: nhiều ngành (ngân hàng, bảo hiểm) không công bố hai mục này.

| năm | members | priced | capex | cfo | equity | gross_profit | net_income | operating_income | revenue | shares_outstanding | total_assets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2016 | 502 | 404 | 89% | 98% | 99% | 57% | 99% | 73% | 91% | 100% | 100% |
| 2017 | 504 | 425 | 89% | 98% | 99% | 57% | 99% | 74% | 91% | 100% | 99% |
| 2018 | 505 | 437 | 88% | 97% | 99% | 54% | 97% | 73% | 90% | 100% | 99% |
| 2019 | 505 | 449 | 89% | 97% | 100% | 56% | 98% | 74% | 96% | 100% | 100% |
| 2020 | 505 | 459 | 88% | 98% | 100% | 60% | 98% | 75% | 97% | 100% | 100% |
| 2021 | 505 | 465 | 88% | 99% | 100% | 60% | 99% | 77% | 97% | 100% | 100% |
| 2022 | 503 | 470 | 89% | 99% | 100% | 59% | 100% | 76% | 98% | 100% | 100% |
| 2023 | 503 | 478 | 89% | 100% | 100% | 60% | 100% | 77% | 98% | 100% | 100% |
| 2024 | 503 | 482 | 87% | 98% | 100% | 58% | 98% | 74% | 96% | 100% | 100% |
| 2025 | 503 | 487 | 86% | 98% | 100% | 57% | 98% | 74% | 96% | 100% | 100% |
| 2026 | 503 | 495 | 81% | 91% | 96% | 56% | 92% | 70% | 90% | 96% | 96% |

## Đối chiếu thành viên S&P 500 với Wikipedia

Nguồn chính: github.com/fja05680/sp500. Đối chiếu: bản sửa Wikipedia tại từng ngày (không hoàn toàn độc lập vì nguồn chính cũng dùng Wikipedia; lệch thường do Wikipedia cập nhật sớm/muộn).

| ngày | nguồn chính | Wikipedia | chỉ nguồn chính | chỉ Wikipedia |
|---|---|---|---|---|
| 2016-01-01 | 504 | 504 | - | - |
| 2016-07-01 | 505 | 504 | ALB LNT UA-C | GAS TE |
| 2017-01-01 | 505 | 505 | - | - |
| 2017-07-01 | 505 | 505 | - | - |
| 2018-01-01 | 505 | 505 | - | - |
| 2018-07-01 | 505 | 505 | - | - |
| 2019-01-01 | 505 | 505 | - | - |
| 2019-07-01 | 505 | 505 | LHX MKTX | HRS LLL |
| 2020-01-01 | 505 | 505 | - | - |
| 2020-07-01 | 505 | 505 | BIO TDY TYL | ADS HOG JWN |
| 2021-01-01 | 505 | 505 | - | - |
| 2021-07-01 | 505 | 505 | - | - |
| 2022-01-01 | 505 | 505 | - | - |
| 2022-07-01 | 503 | 503 | - | - |
| 2023-01-01 | 503 | 503 | - | - |
| 2023-07-01 | 503 | 503 | - | - |
| 2024-01-01 | 503 | 503 | - | - |
| 2024-07-01 | 503 | 503 | - | - |
| 2025-01-01 | 503 | 503 | - | - |
| 2025-07-01 | 503 | 503 | - | - |
| 2026-01-01 | 503 | 501 | CRH CVNA FIX | SOLS |
| 2026-07-01 | 503 | 503 | - | - |
| 2027-01-01 | 503 | 503 | - | - |

## Nhảy giá và ngày hổng đã kiểm (`data/reviewed.csv`)

| table | gate | verdict | số |
|---|---|---|---|
| crypto_futures | gap | that | 3 |
| crypto_futures | jump | that | 272 |
| crypto_spot | gap | that | 7 |
| crypto_spot | jump | that | 454 |
| fundamentals | no_cap | that | 15 |
| fundamentals | shares | loi | 1 |
| stocks_prices | jump | sua_adj | 2 |
| stocks_prices | jump | that | 38 |
| stocks_prices | lost | that | 5 |

## Crypto theo năm

| năm | cặp spot (từng vào top) | mã futures |
|---|---|---|
| 2017 | 6 | 0 |
| 2018 | 19 | 0 |
| 2019 | 60 | 0 |
| 2020 | 101 | 65 |
| 2021 | 144 | 99 |
| 2022 | 155 | 113 |
| 2023 | 169 | 150 |
| 2024 | 181 | 174 |
| 2025 | 184 | 189 |
| 2026 | 170 | 189 |

## Stock perpetual

85 hợp đồng cổ phiếu Mỹ có giá trong bảng stocks, nằm riêng ở bảng `stock_perps`, `stock_perps_funding` (ánh xạ: `data/processed/crypto/stock_perps.csv`), không lọt vào vũ trụ crypto. Ngày đầu sớm nhất 2026-01-28: toàn bộ lịch sử nằm trong đoạn holdout. Giao dịch cả cuối tuần nên chỉ so giá vào ngày sàn chứng khoán mở cửa.

## Giả định và giới hạn
- Giá stocks từ Yahoo: không kiểm được bằng nguồn giá thứ hai.
- Mã đổi tên được nối về mã hiện tại (danh sách đổi mã của nguồn chính và `ticker_overrides` trong config). Ngành GICS là phân loại gần nhất, nên có nhìn trước nhẹ với các đợt đổi phân loại (2018, 2023).
- Spin-off được Yahoo ghi như split: giá trước ngày đó đã chia tỷ số; hai trường hợp Yahoo tính hai lần (DHR 2016, XRX 2017) đã sửa adj_close.
- SEC: bản công bố đầu tiên; quý suy từ số lũy kế lấy ngày nộp muộn nhất trong các số dùng để tính.
- Crypto: bỏ stablecoin, token đòn bẩy, cổ phiếu token hóa (danh sách trong config). Đổi mệnh giá và LUNA 2.0 xử lý theo config. Khối lượng âm trong file zip cũ (tràn số) lấy lại qua REST.
- Vũ trụ crypto tính trên mọi cặp USDT có file trên data.binance.vision, gồm cả cặp đã ngừng; cặp bị gỡ khỏi kho công khai (nếu có) thì không thấy được.
- Futures dùng hợp đồng 1000X, đã quy về 1 coin: BONKUSDT (1000BONKUSDT), FLOKIUSDT (1000FLOKIUSDT), LUNCUSDT (1000LUNCUSDT), PEPEUSDT (1000PEPEUSDT), SHIBUSDT (1000SHIBUSDT).
