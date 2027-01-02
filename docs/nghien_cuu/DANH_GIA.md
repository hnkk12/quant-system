# Đánh giá vòng G1

Bản được kiểm: bản trước khi chạy đoạn để riêng. Mọi số hiệu suất dùng dữ liệu trước 2024-12-24. Không chạy holdout, không sửa code sản phẩm.
Bộ mô phỏng dùng để kiểm được viết lại từ đầu, không import code dự án.

Thuật ngữ: **Sharpe** = lãi vượt lãi gửi tiền trên mỗi đơn vị dao động. **IC** = tương quan hạng giữa điểm mô hình và lãi thật sau đó (0 = không dự đoán được). **Ngoài mẫu** = đoạn mô hình không được học.

**Số lỗi: 2 NGHIÊM TRỌNG, 7 VỪA, 5 NHẸ.**

## Lỗi

### G1-01 · NGHIÊM TRỌNG · LightGBM không có khả năng dự đoán đo được ngoài mẫu, báo cáo không cho biết
- Chỗ: `report/models.py:361` (`ml_section`) chỉ in "Rank IC kiểm định" (đoạn chọn tham số), không in IC của đoạn test. D16 ghi "ML thay được công thức gốc".
- Tái hiện: `chk2.py`, `chk7.py`.
- Bằng chứng: IC ngoài mẫu với nhãn hạng trong ngành: LightGBM **-0,003** (t = -0,08), Ridge -0,008 (t = -0,20). Theo năm tín hiệu 2020-2024, LightGBM từ -0,030 đến +0,004. Với lãi quý thô, 20 quý: +0,003 (t = 0,09). Con số 0,30 của "2019" chỉ là một tín hiệu (31/12/2019).
- Điều cần nói cho đúng: ML hơn công thức gốc về đường vốn (quy tắc PLAN 6.2 được áp đúng), nhưng không có bằng chứng nó xếp hạng được cổ phiếu. 15 mã được chọn hơn 97-98% danh mục ngẫu nhiên (5.000 lần, kể cả khi ghép cùng nhóm vốn hóa; phép thử này không áp trần ngành, không tính phí, và không trừ hao số lần thử). Lãi đó đến từ vài mã giữ lâu (G1-02) và độ nghiêng về mã thanh khoản cao (G1-14), không đến từ xếp hạng cả vũ trụ. Phép thử ngẫu nhiên không kiểm soát được độ nghiêng theo ADV.
- Đề xuất: thêm IC ngoài mẫu theo năm vào `models.html`; ghi một câu trong kết luận và D16: "LightGBM không có IC ngoài mẫu; vào holdout chỉ để kiểm".

### G1-02 · VỪA · 17,9%/năm tập trung vào ít mã và không bền
- Tái hiện: `chk1.py`, `chk2.py`.
- Bằng chứng:
  - 95 mã từng giữ, 58 mã lãi. 5 mã đầu: GOOG, GOOGL, NVDA, AAPL, TSLA. 3 mã đầu = **44%** tổng lãi, 10 mã đầu = 88%.
  - Loại khỏi bảng điểm rồi xây lại: bỏ 3 mã còn **13,4%/năm, Sharpe 0,54**; bỏ 5 còn 10,3%, 0,43; bỏ 10 còn 9,3%, 0,39. Mốc S&P 500: 14,8%, 0,64. (Phép bỏ này biết trước mã thắng, nên là phép thử khắc nghiệt, không phải ước lượng kỳ vọng.)
  - Hạt giống: code không lấy mẫu ngẫu nhiên nên đổi `seed` không đổi kết quả (đọc code, chưa chạy riêng). Thêm nhiễu nhẹ (`feature_fraction` và `bagging_fraction` 0,8, giữ nguyên tham số đã chọn, 5 hạt giống): CAGR **13,5% đến 19,2%**, Sharpe **0,53 đến 0,72**; 3/5 lần không hơn 0,64 của mốc (0,55; 0,64; 0,53). Đây là 5 lần chạy đo độ bền, không dùng để chọn, chưa ghi vào `experiments.csv`.
  - Không phải chỉ beta: beta 1,09; alpha so S&P +2,4%/năm (t = 0,52); hồi quy 5 factor + momentum: alpha +2,5% (t = 0,64). Tức không phân biệt được với 0.
- Đề xuất: đưa bảng đóng góp theo mã và phép "bỏ 3 mã" vào `models.html`. Không chọn lại tham số theo các số này.

### G1-03 · VỪA · Trần 10% mỗi công ty bị vượt vì GOOG và GOOGL tính là hai mã
- Chỗ: `portfolio/construct.py:20` (`select`), `:38` (`cap_weights`): không gộp theo công ty phát hành.
- Bằng chứng (LightGBM nghịch đảo biến động, 2020-2024): giữ cả hai ở 16/20 quý, tổng tỷ trọng trung bình **14,0%**, tối đa **16,2%**, trên 10% ở 15 quý. Cũng là 2 trong 15 suất.
- Đề xuất: gộp hạng cổ phiếu cùng CIK (GOOG/GOOGL, FOX/FOXA, NWS/NWSA): chỉ chọn một hạng, hoặc áp trần cho tổng. Sửa thì kết quả đổi: phải chạy lại và ghi là lần thử.

### G1-04 · VỪA · V, BRK-B, HSY, STZ, TSN không có vốn hóa nên mất E/P, B/P
- Chỗ: `data/fundamentals.py:166` (`_shares`), `config/data.yaml:62` (`shares_equivalent`).
- Tái hiện: `chk3.py`, `chk4.py`.
- Bằng chứng tại 29/12/2023: `market_cap` rỗng cho 5/481 mã gồm V, BRK-B, HSY, STZ, TSN (31/12/2020: 7, thêm BKR, SPG). Bảng `fundamentals` không có dòng `shares_outstanding` nào cho V, STZ, TSN; BRK-B chỉ có đến 30/09/2015 nên cấu hình quy đổi hạng A/B không còn tác dụng; HSY chỉ đến 31/12/2023.
- Hậu quả: công thức gốc loại hẳn các mã này (thiếu định giá); ML nhận NaN. V và BRK-B là hai trong các công ty lớn nhất chỉ số. Chưa đo ảnh hưởng lên lãi.
- Đề xuất: lấy số cổ phiếu nhiều hạng từ thẻ khác (vd. bình quân quy đổi), và thêm cổng "thành viên có giá mà thiếu vốn hóa" (cổng 80% hiện không bắt được).

### G1-05 · VỪA · Thiên lệch sống sót làm LightGBM đẹp hơn, đủ để xóa phần hơn mốc
- Bằng chứng: trong 20 ngày cân 2020-2024, trung bình **6,5%** thành viên không có giá (9,5% đầu 2020, 3,8% cuối 2024), gồm SIVB, FRC, SBNY.
- Đối chiếu ngoài (`chk6.py`): chia đều mọi thành viên của dự án 2020-2024 = 11,4%/năm, Sharpe 0,49; quỹ RSP (S&P 500 chia đều, giá Yahoo) = 10,7%, 0,46. RSP đã trừ phí khoảng 0,2%/năm, và hai cách dựng không giống hệt, nên lệch ròng ước khoảng **+0,5 điểm %/năm** cho chia đều (ước lượng thô).
- Cận xấu cho danh mục 15 mã (giả định, không phải đo): phần vị trí tương ứng 6,5% thua thêm 5% / 10% / 25% mỗi quý → CAGR 16,4% / **15,0%** / 10,6%. Giữ 1 / 2 / 3 mã phá sản kiểu SIVB (mất hết 1/15) → 16,3% / 14,7% / 13,1%. Mốc 14,8%.
- Đề xuất: ghi khoảng này ngay cạnh kết quả trên `models.html`.

### G1-06 · NHẸ · Kịch bản "mã hết giá mất thêm 30%" không kiểm được gì
- Chỗ: `report/pipeline.py`, `scenario_costs` (`haircut30`); D12.
- Bằng chứng: không mã nào trong bảng giá dừng trước 12/2024, 0 lần thanh lý; `haircut30` cho đúng số của `base` (22.726,89). Mã hủy niêm yết đã vắng hẳn khỏi dữ liệu.
- Đề xuất: bỏ kịch bản này với cổ phiếu hoặc ghi rõ "không áp được", thay bằng cận ở G1-05.

### G1-07 · VỪA · `update` khi mất mạng ghi nhầm "Yahoo không có" và khóa cả ngày
- Chỗ: `data/download.py:20-46`, `:81`, `:90`.
- Tái hiện (trên bản sao dữ liệu 3 mã): đặt proxy chết rồi gọi `download.build_stocks`; sau đó bỏ proxy, chạy lại.
- Bằng chứng: lần 1 ghi `AAPL.none`, `MSFT.none`, `^SP500TR.none` rồi chết với `ValueError: No objects to concatenate`. Lần 2, mạng tốt: `yfinance: 0/3 mã cần tải`, vẫn lỗi y hệt, dù file giá cũ còn nguyên.
- Lỗi một phần: giả lập Yahoo trả thiếu 1 mã → `build_stocks` vẫn chạy, MSFT bị bỏ khỏi bảng giá với lý do "Yahoo không có dữ liệu", dù đã có file giá trước đó. Theo đọc code, không cổng nào so số mã với lần trước (chưa chạy cả `update`).
- Đề xuất: chỉ ghi `.none` khi mã chưa từng có giá và các mã khác trong lô tải được; giữ file giá cũ; thêm cổng "số mã giảm so lần trước"; báo "không kết nối được Yahoo".

### G1-08 · VỪA · Chạy `backtest` trên dữ liệu khác sẽ ghi đè sổ lần thử thật
- Chỗ: `evaluation/statistics.py:11`, `:82`; `report/models.py:241`. Khóa trùng không chứa dữ liệu.
- Tái hiện: trên bản sao repo, đặt `QF_DATA_DIR` sang dữ liệu GIẢ, chạy `run.py backtest`.
- Bằng chứng: 6 dòng `baseline` thật bị thay (vd. stocks equal Sharpe 0,41 thành 1,01). Deflated Sharpe sau đó tính trên số giả.
- Đề xuất: khóa thêm hash dữ liệu, hoặc chỉ ghi sổ khi `QF_DATA_DIR` là thư mục thật.

### G1-09 · NHẸ · Phần hơn mốc của C2 phụ thuộc ngày bắt đầu
- Tái hiện: `chk5.py` (đo độ bền, không chọn lại).
- Bằng chứng (Sharpe C2 / BTC): từ 30/04/2018: 0,99/0,83; **01/2019: 1,07/1,12 (C2 thua)**; 2020: 1,18/1,09; 2021: 0,91/0,74; 2022: 0,66/0,63. Đổi cửa sổ trung bình 50-300 ngày (từ 10/2018): 0,98-1,25 so 0,95. Giảm sâu của C2 luôn thấp hơn BTC (39-66% so 67-77%); riêng ngày cân thứ Năm là 73% (đã ghi ở D17).
- Đề xuất: ghi thêm vào D17: lợi thế chắc hơn ở giảm sâu, không chắc ở Sharpe.

### G1-10 · VỪA · Không có README, người mới không biết chạy từ đâu
- Bằng chứng: repo không có `README*`. Không chỗ nào hướng dẫn tạo `.venv`, cài `requirements.txt`, đặt `SEC_CONTACT_EMAIL`, `QF_DATA_DIR`, thứ tự `update → research → backtest → models`, thời gian chạy. Chỉ có `run.py --help`.
- Đề xuất: README ngắn với đúng các lệnh trên và ý nghĩa mã thoát.

### G1-11 · NHẸ · Thông báo lỗi khó hiểu
- `backtest`/`research` với thư mục dữ liệu trống hoặc sai: console chỉ in "Báo cáo: ...html", mã thoát 1, lý do chỉ nằm trong HTML (`run.py:25-36`).
- `models` thiếu bảng, `backtest` với parquet hỏng, thiếu hoặc sai config: traceback dài. Dòng cuối của thiếu bảng là dễ hiểu; parquet hỏng và YAML sai không gợi ý cách sửa.
- Đề xuất: in `errors` ra console; bắt ngoại lệ ở `main`, in một dòng.

### G1-12 · NHẸ · `data_quality.md` luôn ghi vào repo dù `QF_DATA_DIR` trỏ chỗ khác
- Chỗ: `data/update.py:68`. Chỉ đọc code, chưa chạy. Chạy thử trên dữ liệu mẫu sẽ đè báo cáo thật.

### G1-13 · NHẸ · Chưa tính thuế trong khi mức mua bán rất khác mốc
- `config/costs.yaml` đặt `tax_bps: 0` (có ghi giả định). LightGBM mua bán 180%/năm, mốc 7%. Nếu người dùng chịu thuế trên lãi ngắn hạn hoặc thuế theo mỗi lần bán, so sánh đang lạc quan cho chiến lược. Đề xuất: nói rõ trên trang kết quả.

### G1-14 · NGHIÊM TRỌNG · LightGBM gần như là cược vào công ty khổng lồ; "15 mã thanh khoản nhất" còn hơn nó
(Chẩn đoán làm thêm, không phải phương án mới, không ghi vào `experiments.csv`, không dùng để chọn.)
- Tái hiện: `chk8.py`. Cùng ngày cân, cùng vũ trụ, cùng phí và giai đoạn 2020-2024.

| Danh mục | Lãi/năm | Sharpe | Giảm sâu nhất |
|---|---|---|---|
| LightGBM, nghịch đảo biến động | 17,9% | 0,68 | 36% |
| 15 mã ADV cao nhất, chia đều | **21,5%** | **0,74** | 41% |
| 15 mã ADV cao nhất, nghịch đảo biến động | **21,1%** | **0,76** | 37% |
| S&P 500 | 14,8% | 0,64 | 34% |

- Lợi suất ngày của LightGBM tương quan **0,87-0,89** với rổ ADV. Hồi quy LightGBM theo S&P 500 và rổ ADV chia đều: alpha +1,6%/năm (t = 0,36).
- Điểm tương quan hạng với vốn hóa +0,19, với ADV +0,17 (2020-2021: 0,28-0,36; 2022-2024: 0,07-0,11). Tương quan cả vũ trụ không lớn, nhưng đầu bảng nghiêng rõ: mã được chọn ở phân vị ADV 0,71, vốn hóa 0,69; trung bình 4,8/15 mã nằm trong top 15 ADV.
- `adv` là đặc trưng đóng góp lớn nhất vào điểm của các mã được chọn (đóng góp trung bình 0,020, kế tiếp E/P 0,013), đứng đầu ở 31% lượt chọn.
- ADV tính bằng USD nên lẫn cỡ công ty, giá tăng và độ chú ý. Rổ ADV thắng nhờ NVDA, TSLA, AVGO, META: đó là kết quả của riêng giai đoạn này, không phải bằng chứng rổ ADV là chiến lược tốt.
- Chưa kiểm: nhận xét về watchlist hiện tại (INTC, AMD, META, TSLA, NVDA), vì dùng giá mới.
- Đề xuất: đặt rổ "15 mã ADV cao nhất" làm mốc đơn giản trong `models.html`; kết luận ghi rõ LightGBM không hơn mốc này. Bỏ `adv` hoặc trung hòa theo vốn hóa là phương án mới: chỉ làm nếu đăng ký trước, có đếm lần thử.

## Kết luận của quỹ: có rót tiền không?

**Không, cả ba phần.**
- **Cổ phiếu:** LightGBM Sharpe 0,68 so 0,64; bootstrap chênh -0,41 đến +0,38 (khối 63 và 126 phiên cũng vậy), xác suất không hơn mốc khoảng 47%; Deflated Sharpe 0,81 (dưới 0,95); PBO 0,82; IC ngoài mẫu bằng 0; thua rổ 15 mã ADV cao nhất; thiên lệch sống sót cỡ đủ xóa phần hơn. Kết luận "giữ mốc" của dự án là đúng.
- **Crypto C2:** đạt quy tắc đã đăng ký, giảm sâu nhẹ hơn BTC, nhưng khoảng tin cậy chênh Sharpe chứa 0 và vẫn từng mất 60% (73% nếu cân ngày khác). Chỉ đáng theo dõi bằng paper.
- **P2:** ghép hai phần đã chọn trên chính giai đoạn so, giảm sâu 34% so 21% của mốc.

Trước holdout nên làm: G1-01 và G1-14 (ghi đúng kết luận), G1-07, G1-08. G1-03 và G1-04 đổi kết quả nên phải quyết có sửa trước holdout không; sửa thì chạy lại, đếm lần thử, không sửa sau khi xem holdout (D9).

## Đã kiểm, không thấy lỗi

- **Tính lại độc lập khớp:** LightGBM nghịch đảo biến động 22.726,89 USD (báo cáo 22.726,9), CAGR 17,9%, Sharpe 0,683, giảm sâu 36,4%; S&P 500 19.914,29; C2 138.831,77 (138.831,79); BTC 102.469,53. Bao gồm khớp open t+1, spread, phí SEC, TAF, impact, lãi tiền mặt.
- **Một lần cân lại (31/03/2023):** khớp 03/04/2023, 12 lệnh bán, 10 lệnh mua, giá trị 14.497 USD, phí 4,58 USD trên vốn 15.791; tổng tỷ trọng 1. (Đối chiếu qua đường vốn khớp, chưa so từng lệnh với engine.)
- **Chạy lại ML** từ đầu trong worktree: chọn đúng tham số từng năm như báo cáo.
- **Nhìn trộm tương lai:** đọc code đặc trưng, nhãn, purge/embargo, chọn tham số, vũ trụ, khớp lệnh: không thấy rò rỉ. Ngành GICS lấy bản mới nhất (dự án đã ghi). Chọn S6 = LightGBM có nhìn ngoài mẫu (đã ghi).
- **Số SEC theo `filed`:** 40 mã (10 chọn, 30 ngẫu nhiên), khoảng 6.200 giá trị equity, total_assets, lãi, doanh thu có fact gốc để so: lệch 20. Các lệch đã xem: số công bố đầu tiên so với bản sửa về sau, khác thẻ XBRL, hoặc CIK cũ của GOOG; không thấy trường hợp dùng số nộp muộn mà ghi ngày sớm.
- **Chi phí, khớp:** gấp đôi phí còn 17,8%; spread 50 bps + impact gấp 10 còn 16,0%; khớp muộn thêm 1 phiên 18,2%, 5 phiên 16,3%; bỏ lãi tiền mặt không đổi LightGBM, C2 còn Sharpe 0,97.
- **Bootstrap, Deflated Sharpe:** tính lại ra -0,41..+0,38 và 0,813 (báo cáo -0,38..+0,40 và 0,81).
- **Quy tắc chọn** trong `choose()` đúng như đăng ký. Số bộ tham số 16 ≤ 20. 6 dòng baseline cũ bị bỏ (trước khi tiền mặt có lãi) không đổi kết luận.
- **Test:** 142 passed (61 s).
- **CLI:** thiếu lệnh, gõ sai lệnh (mã 2), lệnh chưa làm (mã 3) thông báo rõ. `backtest` chạy hai lần liên tiếp cho cùng số.

## Chưa kiểm
PBO (không tính lại), P1/P2, Ridge và cách "tối ưu", công thức crypto và vũ trụ crypto, futures và perpetual, `risk.html`/VaR, mở HTML bằng trình duyệt, chạy `update` đầy đủ và tải SEC, độ đúng giá Yahoo so nguồn thứ hai, ảnh hưởng của ngành GICS nhìn trước. `watchlist`, `paper`, `monitor` để vòng sau.
