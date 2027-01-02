# Lỗi tìm được (đợt 1)
Chưa sửa gì trong code dự án. Tái hiện chung: `python -m lab.kiem_thu_trang` (số nằm trong các CSV cùng thư mục). Không lỗi nào làm đổi kết luận "ngang S&P 500".

## Vừa
**L1. Ô "Đợt sập cũ nặng nhất -30%" sai theo nghĩa của chính câu đó.** `report/decision.py:254`, dữ liệu từ `config/risk.yaml` (stress chỉ có 2018, 2020, 2022).
Không có 2008. Cùng danh mục hôm nay, 09/10/2007 tới 09/03/2009: giảm 43% nếu 21% vốn chưa niêm yết tính là tiền mặt, 53% nếu phần đó đi theo S&P 500 (S&P 500 giảm 55%). Câu "chỉ nên bỏ vào số tiền chịu được mức sụt 30%" (bước 5) dựa trên số này. File: `stress.csv`.
Gợi ý: thêm 2008 từ `stocks_v2`, hoặc đổi nhãn thành "nặng nhất trong ba đợt 2018, 2020, 2022" và ghi S&P 500 từng giảm 55%.

**L2. Mã lớn có hồ sơ cũ hơn 200 ngày bị loại khỏi danh mục mà không báo riêng.** `features/fundamental.py:9` (STALE) và `:78`; `portfolio/core.py` bỏ mã thiếu vốn hóa.
Đã xảy ra: cân 31/12/2015 N7 không có Alphabet (công ty lớn thứ 2, đáng lẽ 5,7%) vì thiếu hồ sơ quý 3/2015; cả quý 1/2016 không giữ. Ảnh hưởng nhỏ: +0,02 điểm %/năm. Đây là toàn bộ phần chênh giữa bản của tôi và N7.
Gợi ý: mã đang giữ, hoặc có vốn hóa cũ trong top 60, mà thiếu số mới thì dùng số cũ và gắn cờ; không im lặng bỏ.

**L3. Hai số cổ phiếu sai lọt cổng chất lượng.** `config/data.yaml:30` (`max_share_step: 4.0`) chỉ bắt lệch trên 4 lần.
- GOOGL/GOOG kỳ 31/03/2014: hồ sơ đã tính sau tách, bảng splits ghi tách ngày 03/04/2014, nên nhân đôi. Cân 30/06/2014: vốn hóa 788 tỷ thay vì 394 tỷ, tỷ trọng 8,7% thay vì 4,5%.
- WFC kỳ 21/07/2023: 1,82 tỷ cổ phiếu, hồ sơ trước và sau là 3,75 và 3,63 tỷ. Cân 29/09/2023: WFC rớt khỏi top 50, đáng lẽ 0,7%.
Ảnh hưởng: mỗi lỗi khoảng 0,01 điểm %/năm (`anh_huong_loi.csv`). Gợi ý: cảnh báo khi số cổ phiếu đổi trên 1,3 lần mà không có tách hay sáp nhập; 33 chỗ như vậy ở mã từng gần top 60 (`nhay_so_co_phieu.csv`), phần lớn là thật.

**L4. 19 mã (chủ yếu điện, REIT) không có số liệu mới từ khoảng 04-05/2026.** Nguồn SEC companyfacts không trả các quý sau (NEE, DUK, PLD, LNT: đã mở file tải về).
Hiện không đổi danh mục: lớn nhất là NEE 174 tỷ, mã thứ 50 (DELL) 228 tỷ. Nhưng P/E, tăng trưởng của các mã này cũng mất. 21 mã thiếu gồm 19 mã trên, HUBB (không có giá), RKT (L6). File: `thieu_von_hoa.csv`. Gợi ý: đọc bìa hồ sơ như `data/class_shares.py` đang làm.

## Nhẹ
**L5. MU bị gắn "số liệu lạ" oan.** `report/invest.py:20`: quý doanh thu trên 2,5 lần mức giữa thì coi là hồ sơ sai. Doanh thu MU tăng đều 13,6; 23,9; 41,5; 54,2; 63,6 tỷ, không phải một quý nhảy. Trang ghi 1/3 phép kiểm và "chưa đo được lợi nhuận"; tính từ bảng gốc là 4/6, P/E 6,9. SNDK cùng kiểu. Lỗi thật thì chỉ lệch một quý rồi về (DD, LHX).

**L6. RKT mất vốn hóa vì số cổ phiếu tăng thật.** `features/fundamental.py:14` (MAX_SHARES_JUMP = 20): 171 triệu lên 2.840 triệu cổ phiếu, ba hồ sơ gần nhất khớp nhau. Vốn hóa khoảng 44 tỷ, không vào top 50.

**L7. Tách công ty con bị tính như chia tách cổ phiếu.** `features/fundamental.py:117`: tỷ lệ lẻ (GE 1,253) nhân vào số cổ phiếu cho tới hồ sơ sau. GE 28/06/2024 ghi 218 tỷ, đúng khoảng 174 tỷ. 51 lượt mã-ngày cân, tỷ trọng lệch tối đa 1,3 điểm %, CAGR lệch 0,01 điểm %/năm (15,41% so 15,40%).

**L8. Nhãn thời gian.** `evaluation/methods.py:127` và `:378`: N7 chạy 04/04/2011 tới 30/09/2024, trang và D42 ghi "2011-2024". Đủ kỳ (03/01/2011-23/12/2024): 15,4% so 13,9%/năm thay vì 15,0% so 13,6%.

## Đã soát, không thấy lỗi
- Nhìn trước tương lai: chỉ dùng hồ sơ nộp trước ngày cân; không hồ sơ nào có ngày nộp trước ngày cuối kỳ; lãi tính từ phiên sau khi khớp; thành viên đúng ngày; không trùng công ty; không mã nào trong lõi mất giá giữa quý.
- Trang Mua gì: cả 50 mã khớp về tỷ trọng, dao động dự báo; phép kiểm, P/E, tăng trưởng khớp 49/50 (trừ MU); beta 1,15; dao động 26%; ngày xấu 1,7%/2,6%; ba đợt stress. File: `trang_mua_gi.csv`.
- Vốn hóa nhiều hạng cổ phiếu: BRK-B 1.244 tỷ, GOOGL 3.558 tỷ (gộp mọi hạng), V 841 tỷ, META 1.864 tỷ; số cổ phiếu 6 kỳ gần nhất của cả 50 mã liền mạch. Tôi không có nguồn ngoài để đối chiếu.
- 36 lần giá nhảy trên 35%/ngày khi đang là thành viên 2011-2024 (`gia_nhay.csv`): xem tên và ngày, không thấy chỗ nào giống lỗi dữ liệu; chưa đối chiếu nguồn ngoài.
