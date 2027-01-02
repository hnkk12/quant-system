# Báo cáo kiem-thu, đợt 1 (L4a-L4e)
Mọi hiệu suất dừng ở 23/12/2024. Lỗi kèm file:dòng ở `LOI.md`.

## Kết luận
1. **Con số 15,0%/năm là thật.** Viết lại từ bảng gốc ra 15,01% so 15,02% của N7, tương quan lãi ngày 0,99996.
2. **Phần hơn S&P 500 chủ yếu không do thiếu mã rời sàn.** Đủ kỳ 2011-2024, lõi 50 hơn 1,55 điểm %/năm: 0,35 là phần tập "mọi thành viên cân theo vốn hóa" cũng hơn S&P 500 thật (dữ liệu thiếu, cách tính trọng số), 1,20 là do nghiêng về công ty lớn. Quỹ thật XLG (50 công ty lớn nhất, đủ mã rời sàn, đã trừ phí) lãi 15,1%/năm, xác nhận điều này.
3. **Nhưng nghiêng về công ty lớn là chuyện của giai đoạn này.** XLG thua SPY 1,5 điểm %/năm ở 05/2005-2010. OEF (100 công ty) từ 10/2000 tới 2024 thua SPY 0,25 điểm %/năm.
4. **Lõi 50 bền với cách làm, không bền với mã.** Đổi ngày cân, chu kỳ, phí, trễ gần như không đổi kết quả. Bỏ AAPL và NVDA thì còn 13,6%/năm, dưới S&P 500 (13,9%).
5. **Không chứng minh được là hơn, và sẽ còn lâu mới được.** Lợi thế thật 1%/năm cần khoảng 77 năm dữ liệu, 2% cần 19 năm, 3% cần 9 năm.

Trang Mua gì ghi "ngang S&P 500, chưa chứng minh được là hơn": đúng với số liệu.

## L4a. Tính lại độc lập (`l4a.csv`)
| 04/04/2011-30/09/2024 | Lãi/năm |
|---|---|
| Bản của tôi | 15,01% |
| N7 bản c | 15,02% |
| S&P 500 tính cả cổ tức | 13,62% |

Vốn hóa tự dựng khớp `mcap.parquet` ở mọi ô cùng có số (70.610 ô, không ô nào lệch quá 1%). Chỉ một ngày cân khác nhau: 31/12/2015, N7 thiếu Alphabet (LOI L2).
Tôi đọc thấy hai số đích 15,0% và 13,6% trong đề bài trước khi viết; code N7 chỉ mở sau khi bản của tôi đã ra số.

## L4b. Độ bền (`grid.csv`, `offset.csv`, `ngay_bat_dau.csv`, `bo_ma.csv`, `dong_gop.csv`)
Kỳ 03/01/2011-23/12/2024, trễ 1 phiên, phí 10 bps:

| | Lãi/năm | Sharpe | Giảm sâu |
|---|---|---|---|
| Lõi 50 (trần 10%, quý) | 15,4% | 0,84 | 29,8% |
| Mọi thành viên, cân theo vốn hóa | 14,2% | 0,79 | 33,5% |
| S&P 500 tính cả cổ tức | 13,9% | 0,77 | 33,8% |
| XLG, quỹ thật | 15,1% | 0,83 | 30,5% |

- **Lưới** 2.368 ô khả thi: cấu hình đang dùng ở phân vị 72 về lãi, 82 về Sharpe, 94 về giảm sâu. Không phải ô đẹp nhất. 99,6% số ô hơn S&P 500, nhưng các ô gần như cùng một danh mục nên đây không phải 2.368 bằng chứng.
- **Ngày cân** lệch 0-62 phiên: lãi 15,2% tới 15,5% (độ lệch chuẩn 0,07 điểm), Sharpe 0,826 tới 0,842. Ngày đang dùng ở phân vị 79. May rủi do ngày cân không đáng kể.
- **Phí, trễ, chu kỳ:** phí 50 bps còn 15,3%; trễ 21 phiên còn 15,3%; cân tháng tới cân năm 15,3-15,4%. Vòng quay 17%/năm.
- **Số mã:** càng ít mã càng lãi (10 mã 18,3%, 100 mã 14,9%, không trần). Đó là dấu vết của vài mã khổng lồ, không phải gợi ý mua 10 mã: 10 mã giảm sâu 39%.
- **Ngày bắt đầu:** giữ 1 năm hơn S&P 500 ở 64% số tháng vào, 3 năm 70%, 5 năm 86% (các quãng chồng nhau). Quãng 3 năm tệ nhất kém 2,5 điểm %/năm (vào cuối 07/2012).
- **Theo mã:** AAPL, NVDA, MSFT góp 37% tổng lãi.

| Bỏ mã (chọn sau khi đã biết kết quả) | Lõi 50 | Mọi thành viên, cùng bỏ |
|---|---|---|
| Không bỏ | 15,4% | 14,2% |
| AAPL | 14,5% | 13,7% |
| NVDA | 14,6% | 13,7% |
| AAPL và NVDA | 13,6% | 13,1% |
| 5 công ty góp nhiều nhất (AAPL, NVDA, MSFT, AMZN, Alphabet) | 11,6% | 12,0% |

So cho công bằng phải nhìn cột phải: bỏ 5 công ty thì phần nghiêng về công ty lớn mất hẳn.

**Thiếu mã rời sàn** (`thieu_ma.csv`): thiếu giá 32% thành viên đầu 2011, 10% đầu 2020, 4% đầu 2024. "Mọi thành viên" vẫn hơn S&P 500 0,9-1,0 điểm % ở 2023-2024, khi gần đủ mã, nên thiếu mã không giải thích hết 0,35 điểm. Phần còn lại nhiều khả năng do S&P tính theo cổ phiếu lưu hành tự do; tôi chưa có dữ liệu để tách.

## L4c. Cỗ máy tìm kiếm (`null.csv`, `co_may.csv`, `spa.csv`)
**50 mã ngẫu nhiên**, tỷ trọng kiểu vốn hóa, giá thật (2.000 danh mục): giữa 12,8%/năm, 90% nằm trong 10,5-15,1%. Lõi 50 ở phân vị 97 về lãi, 98 về Sharpe. Tức "lớn" có tác dụng ở 2011-2024; mọi danh mục này cùng một giai đoạn nên không nói gì về giai đoạn khác.

**Chọn bản tốt nhất ở đoạn TÌM rồi chấm ở KIỂM**, trên thị trường giả mà mọi bản có lãi kỳ vọng đúng bằng mốc:

| Số bản thử | "Hơn S&P 500" ở TÌM | p < 5% ở TÌM | Hơn cả lãi và Sharpe ở KIỂM | Thêm điều kiện giảm sâu | Thêm p < 5% ở KIỂM |
|---|---|---|---|---|---|
| 24 | 87% | 11% | 38% | 21% | 1,7% |
| 100 | 98% | 28% | 38% | 20% | 1,8% |
| 352 | 99,7% | 50% | 41% | 24% | 1,7% |

- Kết quả đẹp ở đoạn TÌM không có giá trị gì. Hơn ở KIỂM mà không có ý nghĩa thống kê thì cứ khoảng 5 lần có 1 lần là ăn may. Mức "theo dõi giả lập" trong luật đã khóa vì thế không nên đọc là bằng chứng (tôi chưa mô phỏng hai điều kiện phí gấp đôi và bản lân cận).
- Chiều ngược lại: cài một bản hơn thật 4%/năm vào 24 bản, cả quy trình chỉ cho qua 12% số lần; hơn thật 2% thì 3%. Cỗ máy ít báo nhầm nhưng cũng bỏ sót gần hết. "352 bản không bản nào thắng" không chứng minh là không có gì.

**Reality Check, SPA** (H0: không bản nào hơn mốc; các đường lãi còn lưu, không phải đủ 352 bản):

| Nhóm | Số bản | Tốt nhất | p Reality Check | p SPA |
|---|---|---|---|---|
| N7 + N3, 2011-2024 | 10 | N7 c | 0,50 | 0,18 |
| F0 và ML cổ phiếu, 2020-2024 | 18 | ADV_equal | 0,54 | 0,63 |
| Gộp cổ phiếu, 2020-09/2024 | 28 | ADV_equal | 0,76 | 0,77 |
| Trộn cổ phiếu và crypto, 2020-2024 | 4 | P2 | 0,02 | 0,06 |
| Lưới số mã x trần | 25 | 10 mã, trần 15% | 0,03 | 0,05 |

- Các nhóm còn lại (công thức gốc, crypto so BTC, hai nhóm Q2): p từ 0,86 trở lên.
- P2 là ca đáng học nhất: gần như có ý nghĩa ở 2020-2024, rồi holdout đã công bố (`report/holdout.csv`) cho 1,8%/năm so 12,3% của S&P 500.
- Lưới 10 mã p khoảng 0,05: PBO 0,73, và số mã nào tốt nhất là biết sau. Không dùng để đổi cấu hình.
- Deflated Sharpe của phần N7 c hơn S&P 500, trừ hao 352 lần thử: 0,05 (cần 0,95).

## L4d. Sức mạnh (`power.csv`, `power_so_nam.csv`)
Độ lệch bám của lõi 50 so S&P 500: 3,5%/năm (lãi tháng). Lợi thế đo được 1,36%/năm (log), t = 1,44.

| Lợi thế thật mỗi năm | Số năm (80% cơ hội phát hiện, 1 phía 5%) | Nếu trừ hao 352 lần thử | Cơ hội phát hiện với 14 năm |
|---|---|---|---|
| 1% | 77 | 248 | 28% |
| 2% | 19 | 62 | 68% |
| 3% | 9 | 28 | 94% |

Với 14 năm, chỉ lợi thế từ khoảng 2,3%/năm mới dễ thấy. Mô phỏng bootstrap khớp công thức trong 0,04.
Theo dõi giả lập 1-3 năm gần như không phân biệt được gì.

## L4e. Dữ liệu và trang Mua gì
Cả 50 mã khớp về tỷ trọng, dao động; phép kiểm khớp 49/50 (`trang_mua_gi.csv`). Không thấy nhìn trước. Bốn lỗi vừa, bốn lỗi nhẹ trong `LOI.md`; quan trọng nhất với người dùng là ô "Đợt sập cũ nặng nhất -30%" bỏ qua 2008 (43-53%).

## Chưa chắc
- Vốn hóa hiện tại chỉ soát bằng tính nhất quán trong dữ liệu của dự án, chưa có nguồn ngoài.
- Mã rời sàn trong lõi 50 suy ra gián tiếp từ XLG (lệch 0,3 điểm %/năm, t = 1,1), chưa liệt kê được mã nào bị thiếu.
- Kiểm định chênh Sharpe trong cỗ máy dùng công thức Jobson-Korkie/Memmel (giả định lãi độc lập theo ngày).
- Khi soát rủi ro tôi có chạy tay danh mục hôm nay qua nửa đầu 2025 (một đoạn stress); không dùng, không lưu, không phải hiệu suất chiến lược nào.

## Chạy lại
`python -m lab.kiem_thu_do_ben`, `lab.kiem_thu_dong_gop`, `lab.kiem_thu_suc_manh`, `lab.kiem_thu_co_may gia may spa`, `lab.kiem_thu_trang`; test: `tests/test_lab_kiem_thu.py` (8 test).
Đợt 2: đưa bảng tỷ trọng theo ngày vào `simulate_slow` hoặc `simulate_fast` trong `lab/kiem_thu.py`; hai bản khớp nhau tới 1e-10. Không dùng nguồn web nào.
