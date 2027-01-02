# Khóa tham số cửa 2, họ H (chờ duyệt)
Cửa 2: 2022-01-01 đến 23/12/2024, mỗi bản một lần. Không có cửa 3.

| bản | tham số | hash |
|---|---|---|
| H3-c4d9e19c29 | 10 coin thanh khoản nhất, mở khi funding 7 ngày > rf+5%, đóng khi < rf, trần 20% | c4d9e19c29 |
| H1-7566a46963 | BTC, ETH chia đều, luôn mở | 7566a46963 |

Cửa 1 (01/2020-31/12/2021):
| bản | Sharpe | lãi/năm | giảm sâu | lãi vượt rf/năm (95%) | phí x2 | số lần thanh lý | 60/40 + 10% (60/40 = 1,06) |
|---|---|---|---|---|---|---|---|
| H1 | 1,96 | 13,7% | 9,2% | 12,7% (0,7..22,5) | 11,0% | 1 | 1,17 |
| H2 | 1,90 | 13,2% | 9,1% | 12,3% (0,4..22,2) | 10,1% | 1 | 1,16 |
| H3 | 2,66 | 13,0% | 5,0% | 12,0% (4,8..19,8) | 6,8% | 5 | 1,15 |

Cả 3 đạt 5/5. Chọn theo số tiêu chí rồi Sharpe.
Cần biết trước khi duyệt:
- Cửa 1 là 2020-2021, funding cao bất thường; không nên coi 13%/năm là mức thường.
- Sàn sập: mất ký quỹ (~1/3 vốn) cần ~3 năm lãi để bù; mất toàn bộ vốn trên sàn (~100% khi đang mở) là không gỡ được.
- Thanh lý tính theo giá cao nhất trong ngày (ETH 13/03/2020 có râu giá 323 so đóng cửa 134), thận trọng hơn giá đánh dấu.
- Chưa mô hình: trượt giá theo khối lượng, giới hạn ký quỹ theo bậc, ADL, rủi ro stablecoin.

## Quyết định duyệt (trước khi cửa 2 chạy)
DUYỆT: đúng 2 bản H3-c4d9e19c29 và H1-7566a46963, mỗi bản một lần.
- Tính lại độc lập H1 ở cửa 1: 13,1%/năm, Sharpe 1,87, giảm sâu 9,4%, 1 lần thanh lý (báo 13,7%; 1,96; 9,2%; 1). Khớp. Đã đọc `alpha/carry.py`: tín hiệu dùng funding tới t-1, không thấy nhìn trước.
- Báo thêm, chỉ để hiểu: lãi vượt rf theo từng năm 2022, 2023, 2024 (cửa 1 của tôi: 2020 +3,8%, 2021 +20,8%, tức lãi dồn vào một năm); lãi vượt rf khi bỏ năm tốt nhất; tỷ lệ thời gian có vị thế; tuần tệ nhất, gồm tuần FTX sập 11/2022.
- Giữ nguyên tiêu chí. Qua được cũng phải ghi "thiếu cửa 3, còn rủi ro mất vốn trên sàn, chưa ổn định".
Họ I: chạy cửa 1 khi RAM trống trên 3 GB, một tiến trình; không đủ RAM thì chờ, không cắt bớt phép kiểm.
