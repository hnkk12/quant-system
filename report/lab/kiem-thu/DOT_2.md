# Báo cáo kiem-thu, đợt 2: tính lại L1, L3 và soát 
Code tự viết ở `lab/kiem_thu_dot2.py`, không gọi code của L1, L3. Đối chiếu từng số: `doi_chieu_L1_L3.csv`.
Mọi hiệu suất dừng trước 24/12/2024. Riêng mục 3 dùng lãi ngày của danh mục hiện tại, gồm cả đoạn để riêng, để đo độ rộng rủi ro, đã trừ trung bình; không tính và không báo lãi của đoạn đó.

## Kết luận
1. **Số của L1 và L3 đúng.** 251/252 số khớp trong dung sai (số tính thẳng: tới 4 chữ số; p bootstrap: 0,02; bao phủ: một kỳ). Số lệch duy nhất là p Kupiec 95% (0,35 so 0,60), do một kỳ trong 97 kỳ nằm sát biên của mẫu ngẫu nhiên; không đổi kết luận.
2. **Nhưng "phân phối 12 tháng đạt kiểm định" nói mạnh hơn bằng chứng.** Với đúng giả định trang đang dùng (8%/năm), mẫu chính French 1931-2024 chỉ đạt ở 4/12 điểm bắt đầu. L3 báo điểm đầu tiên, là một trong 4 điểm đạt đó.
3. **Cách này không báo trước được đợt sập.** Cuối 10/2007 nó cho khả năng lỗ quá 30% là 0,9%; 12 tháng sau thị trường Mỹ mất 38%. Tháng 9/1973 nó cho 0,2%; sau đó mất 34%.
4. **L1: phần hơn của `ca_bon` ngoài Mỹ nằm gần hết ở 1990-2004.** Từ 2005, ba trong bốn vùng không còn hơn.
5. **Trang Mua gì: không tạo lỗi nặng.** Danh mục 50 mã không đổi vì các lỗi còn lại. Có 3 mã bị cờ oan và 1 vốn hóa sai, đều không ảnh hưởng tỷ trọng.

## 1. L1a, công ty lớn nhất so thị trường Mỹ, 07/1926-11/2024
Khớp hết: 9,96% so 10,29%/năm; Sharpe 0,447 so 0,450; giảm sâu 82,0% so 83,7%; cả 11 thập kỷ của hai chuỗi; tỷ lệ thua trượt 54/51/55/67%.
- **Tỷ lệ thua trên kỳ rời nhau phụ thuộc tháng bắt đầu.** Kỳ 10 năm: 44% tới 88% (báo cáo ghi 56%, chỉ 9 kỳ). Kỳ 5 năm: 47% tới 72%. Đừng trích con số 47% hay 56% một mình.
- Con số 67% (trượt 10 năm) dồn theo giai đoạn: gần 0% với kỳ kết thúc trong thập niên 1930, 1990 và 2020; 87-98% ở thập niên 1940, 1960, 1970, 1980 và 2010. Nó không phải "xác suất" cho 10 năm tới.

## 2. L1b, `ca_bon`
CAGR, Sharpe, chênh Sharpe khớp ở cả 5 vùng, phí thường và gấp đôi. p tôi tính lệch tối đa 0,02 (mẫu ngẫu nhiên khác). Holm thấp nhất: Asia Pacific 0,23 (báo cáo 0,24). Phí gấp đôi: chỉ Asia Pacific còn hơn thị trường. **Xác nhận: không đủ chuẩn.**

Tôi tách thêm hai đoạn (mô tả sau khi đã xem, `l1b_theo_doan.csv`), lãi/năm sau phí thường:

| Vùng | 11/1990-2004: ca_bon / thị trường | Chênh Sharpe | 2005-11/2024: ca_bon / thị trường | Chênh Sharpe |
|---|---|---|---|---|
| Developed ex US | 7,1% / 6,1% | +0,060 | 5,6% / 5,7% | -0,002 |
| Europe | 11,1% / 9,9% | +0,079 | 5,6% / 5,7% | -0,006 |
| Japan | 0,3% / -0,6% | +0,039 | 4,6% / 4,7% | -0,004 |
| Asia Pacific ex Japan | 14,3% / 11,8% | +0,119 | 7,1% / 6,6% | +0,025 |

**Chọn ở TÌM có dùng KIỂM không: không thấy dấu hiệu.**
- `find()` chỉ đọc cửa sổ 07/1963-12/2004 của Mỹ. Danh sách 8 bản và vòng quay trùng đăng ký.
- Theo giờ file: `lab/lich_su.py` sửa xong, rồi khóa, rồi mới mở KIỂM. Hai bản khóa đúng là hai Sharpe cao nhất của bảng TÌM.
- Giới hạn: file khóa chỉ được commit cùng kết quả, nên thứ tự chỉ dựa vào giờ file. Dữ liệu KIỂM đã nằm trên máy từ trước khi khóa.
- KIỂM ngoài Mỹ 1990-2004 trùng thời gian với TÌM, nên phần đó không phải bằng chứng ngoài thời gian. Đây lại là phần chứa gần hết lợi thế.

## 3. L3b, phân phối 12 tháng (`l3b_bao_phu.csv`)
| Khối 21 phiên, 10 năm; lãi giả định bằng trung bình lịch sử | Bao phủ 50/80/95% | Lỗ >10%: dự báo / thực tế | Lỗ >20% | Lỗ >30% |
|---|---|---|---|---|
| Lõi 50, 13 kỳ | 69/77/92% (báo cáo 69/85/92) | 11,3% / 0% | 3,6% / 0% | 0,8% / 0% |
| French 2005-2024, 19 kỳ | 53/89/95% | 12,5% / 5,3% | 4,4% / 5,3% | 1,1% / 5,3% |
| French 1931-2024, 97 kỳ | 56/78/93% (báo cáo 56/78/94) | 14,5% / 13,4% | 6,0% / 3,1% | 2,3% / 1,0% |

Chỗ lệch bao phủ đều là đúng một kỳ. Kupiec không bác mức nào.

**Tỷ lệ điểm bắt đầu đạt đủ 9 phép thử, French 1931-2024** (báo cáo L3 không nêu, dù có trong `bao_phu.csv`):

| Lãi giả định | 6% | 8% (trang đang dùng) | trung bình lịch sử | 10% |
|---|---|---|---|---|
| Đạt | 0/12 | **4/12** | 9/12 | 11/12 |

Lý do trượt: thị trường thật lãi trung bình 11,9% mỗi 12 tháng, nên giả định 8% đoán lỗ quá nhiều (33% so 24% thực tế). Sai về phía thận trọng, nhưng không gọi là "đã kiểm đúng" được.

**10 năm gần nhất không có đợt sập như 2008 thì sao?** (`l3b_theo_10_nam_truoc.csv`, lãi 8%)
- Trung bình thì đuôi không lệch nhiều: 637 điểm mà 10 năm trước không có đợt giảm 40%, dự báo lỗ >20% là 2,8%, thực tế 3,5%; lỗ >30% là 0,6% và 0,6%.
- Nhưng các lần đó dồn vào vài đợt (1969, 1973), và ngay trước mỗi đợt con số trên trang sẽ gần 0. Hơn nữa, các điểm này chồng nhau nên chỉ tương đương khoảng 50 kỳ độc lập.

### Danh mục hôm nay (`outlook_hom_nay.csv`)
Tính riêng từ giá gốc: 9/9 số khớp với `report.decision.compute()["ahead"]` trong 1 điểm %.

| Cách tính | Lãi giả định | Khoảng 90% của 10.000 | Khả năng lỗ | >10% | >20% | >30% |
|---|---|---|---|---|---|---|
| Như trang | 8% | 7.520-14.460 | 37% | 20% | 8% | 3% |
| Như trang | 4% | 7.240-13.930 | 44% | 25% | 11% | 4% |
| Như trang | 6% | 7.380-14.190 | 40% | 22% | 10% | 3% |
| Như trang | 10% | 7.650-14.730 | 33% | 17% | 7% | 2% |
| Khối 126 phiên | 8% | 7.700-13.730 | 32% | 17% | 7% | 2% |
| Thị trường Mỹ từ 1926 nhân beta 1,15 | 8% | 7.390-14.620 | 38% | 21% | 9% | 3% |
| Như trên, khối 126 phiên | 8% | 7.130-14.320 | 35% | 20% | 10% | 4% |

Bỏ lần lượt từng năm trong 10 năm: lỗ >20% từ 6% tới 9%, lỗ >30% từ 1% tới 3%.
Lấy cả 98 năm lịch sử cũng chỉ ra gần cùng con số, vì cách này xáo trộn các tháng nên không tạo lại được một đợt sập kéo dài. Danh mục này qua 2007-2009 mất 48% trong 12 tháng xấu nhất, trong khi mô hình cho khả năng lỗ quá 40% dưới 1%.

### Nên đưa gì lên web
1. **Dùng được:** "10.000 sau 12 tháng: 9 trên 10 kịch bản nằm trong khoảng 7.500 tới 14.500", làm tròn tới trăm, kèm giả định 8% ngay cạnh số.
2. **Khả năng lỗ: ghi khoảng, không ghi một số.** "Khoảng 1/3 tới 2/5 (33-44%), tùy lãi trung bình là 10% hay 4%/năm". Ô "36%" ở đầu trang cho cảm giác chính xác không có thật. Con số này do giả định lãi quyết định, không phải do dữ liệu.
3. **Lỗ quá 10% và quá 20%: giữ, ghi "khoảng 1/5" và "khoảng 1/12".**
4. **Bỏ dòng "Lỗ quá 30%: 3%".** Đây là chỗ dễ hiểu nhầm nhất, đặt ngay trên bảng ghi đợt sập -53%. Thay bằng câu: "Cách tính này không lường được đợt sập như 2008: ngay trước đợt đó nó chỉ cho khoảng 1% khả năng lỗ quá 30%. Nếu 2008 lặp lại, danh mục này giảm khoảng 53% từ đỉnh."
5. **Không ghi "đạt kiểm định" cho mức 8%.** Câu đúng: "Độ rộng khoảng này khớp với thị trường Mỹ 1931-2024; mức lãi 8% là giả định." Trang Kiểm thử đang ghi "đạt kiểm định" ở `report/lab_page.py:131`.
6. Bước 5 của trang (`year_ahead`, `report/decision.py:220`) hiện không nhắc giả định 8%. Phải ghi lại ở đó.

## 4. L3a: giữ HAR
Khớp tới 4 chữ số: QLIKE KIỂM của HAR 0,434, bản đề cử 0,642, p 0,23; TÌM 0,342 và 0,281; tháng 02/2020 là 15,5 và 30,0. **Đồng ý giữ HAR**, vì luật đòi bản mới phải hơn ở KIỂM mà nó không hơn.

Đừng hiểu là HAR tốt hơn: bản đề cử thấp hơn ở 5/7 năm (2019, 2021-2024) và có trung vị thấp hơn (0,114 so 0,165). Nó thua vì 2018 và 2020 (`l3a_qlike_theo_nam.csv`).

## 5. Soát trang Mua gì
| Nặng | Chỗ | Lỗi | Ảnh hưởng | Cách tái hiện, gợi ý |
|---|---|---|---|---|
| Nhẹ | `report/invest.py:23-24` `odd_revenue` | Quý đầu cửa sổ không có quý liền trước, `step` là NaN, `~NaN.between()` thành True, nên chỉ xét theo trung vị | EXE, KEY, RKT bị cờ "số liệu lạ" oan vì quý 09/2024 thấp; mất P/E và tăng trưởng trên trang. Không mã nào trong 50 mã | `step.fillna(1)` hoặc bỏ quý đầu |
| Nhẹ | `report/decision.py:71` `fill_caps` | Số cổ phiếu mới của RKT (2.840 triệu, 30/09/2026) bị ngưỡng nhảy vọt chặn, nên lấy vốn hóa cũ 31/03/2026 | Vốn hóa RKT 12,5 tỷ, theo số mới là 43,6 tỷ. Ngưỡng vào danh mục là 228 tỷ nên không đổi gì | Ghi RKT là "không chắc" thay vì "chỉnh theo giá" |
| Nhẹ | như trên | Nhân bằng `adj_close` (gồm cổ tức) thay vì `close` | Vốn hóa cao hơn tối đa 1,1% ở 21 mã. Không đổi danh mục (lớn nhất là NEE 175 tỷ) | Dùng `close` |
| Nhẹ | như trên | Lấy từ `stocks_v2/mcap`, mà tôi không thấy `run.py update` đụng tới bảng này | Số sẽ cũ dần mỗi quý, quá 2 năm thì mất hẳn | Tính lại từ bảng `stocks` |
| Nhẹ | `report/decision.py:45` `crash_2008` | 11 mã chưa niêm yết (20,7% vốn) đi theo S&P 500 với beta 1, trong khi beta nhóm này là 1,46 | -52,9% thành -54,9% nếu dùng beta từng mã. Trang đã ghi "có thể xấu hơn" | Có thể để nguyên |

- `crash_2008` tính lại: lãi lỗ -50,7%, giảm sâu 52,9%, S&P 500 -55,3%. Khớp.
- Bỏ cờ cho MU, SMCI, SNDK là đúng: doanh thu tăng nhiều quý liền. Cả ba vẫn không qua bộ lọc vì biến động cao và giảm sâu.
- DD, DLTR, LHX, NI, OXY, AMCR vẫn bị bắt như cần. Quý lạ xa hơn 27 tháng chỉ có MTB, và mã này không qua bộ lọc.
- `tests/test_invest.py` và test của tôi đều đạt.

## Điều chưa chắc
- Tách 1990-2004 và 2005-2024 ở mục 2, và tách theo 10 năm trước ở mục 3, là làm sau khi đã xem kết quả; chỉ để hiểu, không để chọn.
- Tôi dùng cùng file French và cùng bảng giá với L1, L3. Lỗi nằm trong dữ liệu nguồn thì cả hai cùng sai.
- Chưa tính lại L1c, L3c, FHS, GJR, LightGBM, LSTM; chưa đối chiếu L3a trên lõi 50 và từng mã.
