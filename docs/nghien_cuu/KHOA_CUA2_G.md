# Bản khóa cửa 2, họ G (chờ duyệt)
Mọi bản cửa 1: report/quant_q1_G.csv; cách tính chốt trước: DANG_KY.md mục họ G.
Muốn duyệt: thêm một dòng bắt đầu bằng chữ DUYỆT rồi dấu hai chấm. Code từ chối chạy nếu thiếu; duyệt ở KHOA_CUA2.md (vòng 1) không dùng được.

| bản | hash | nội dung | mốc |
|---|---|---|---|
| G5-f76f92a2a0 | f76f92a2a0 | 60% bốn rổ lớn chia đều + 40% trái phiếu trung hạn, cân quý | 60/40 |
| G4-91ecc3b026 | 91ecc3b026 | bốn rổ lớn, nghịch đảo biến động 252 phiên, cân quý | S&P 500 |

Cửa 2: 2015-2019, mỗi bản một lần.

## Cửa 1 (tới 31/12/2014)
| bản | từ | Sharpe | mốc | lãi/năm (mốc) | giảm sâu (mốc) | cửa sổ 3 năm hơn mốc | chênh Sharpe 95% | DSR | mục 1-4 |
|---|---|---|---|---|---|---|---|---|---|
| G1 | 07/1964 | 0,48 | 0,37 | 11,9% (9,9%) | 54% (55%) | 91% | +0,05 .. +0,17 | 0,39 | đạt cả |
| G3 | 07/1964 | 0,42 | 0,37 | 10,9% (9,9%) | 54% (55%) | 89% | +0,02 .. +0,09 | 0,26 | đạt cả |
| G4 | 07/1964 | 0,49 | 0,37 | 11,9% (9,9%) | 52% (55%) | 91% | +0,06 .. +0,17 | 0,41 | đạt cả |
| G5 | 01/1992 | 0,70 | 0,57 | 9,7% (8,6%) | 31% (32%) | 87% | +0,05 .. +0,22 | 0,81 | đạt cả |

PBO họ G 0,004.

## Cần biết trước khi duyệt
1. G2, G6 không dựng được: French không có bảng biến động thấp theo ngày (chỉ tháng). Đúng chữ đăng ký ("nếu có bảng ngày") nên tôi không thay bằng cách khác.
2. Không bản nào đạt mục 5 ở cửa 1: DSR < 0,95 với 174 lần thử cộng dồn. Ở cửa 2 (5 năm) DSR gần như chắc còn thấp hơn, nên kết quả tốt nhất có thể là "qua kiểm, chưa đạt ổn định".
3. Đây là các nhân tố đã công bố, phần lớn được tìm ra chính trên dữ liệu trước 2015; cửa 1 vì vậy không phải bằng chứng độc lập.
4. Rổ French không mua được: phí giả định, chưa có trượt giá theo quy mô, chưa trừ thuế. Qua cửa 2 thì còn phải kiểm bằng ETF thật.
5. 2015-2020 giá trị yếu (đề bài đã nêu), rổ vẫn giữ đủ bốn nhân tố.

## Quyết định duyệt (trước khi cửa 2 chạy)
DUYỆT: đúng 2 bản G5-f76f92a2a0 và G4-91ecc3b026, mỗi bản một lần.
- Tính lại độc lập ở cửa 1: G1 Sharpe 0,49 (báo 0,48), G5 0,69 (báo 0,70), 60/40 0,61 (báo 0,57, khác ngày bắt đầu). Khớp. Đồng ý bỏ G2, G6.
- Giữ nguyên mọi tiêu chí.
- **Bản ETF thật, khóa ngay bây giờ:** chia đều VLUE, QUAL, MTUM, cân hàng quý (không có ETF riêng cho "đầu tư thận trọng"); ghép 40% IEF cho G5; G4 thì nghịch đảo biến động 252 phiên trên 3 quỹ. Chỉ chạy nếu bản French tương ứng qua mục 1 ở cửa 2; dùng đúng cửa 2 và cửa 3, mỗi cửa một lần, phí 3,1 bps. Không đổi quỹ sau khi thấy số. Báo mức lệch so với bản French.
- Bản nào qua mục 1-4 ở cửa 2: trình KHOA_CUA3_G.md.
