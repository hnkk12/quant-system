# Đánh giá vòng G2 (sau holdout)

Kiểm trên các trang thật, xem ở màn 1440 và 390 px. Lệnh được thử trên bản sao dữ liệu nhỏ (60 cổ phiếu, 25 coin). Không chạy lại holdout, không đổi chiến lược, tham số hay số liệu. Phần này ghi TRƯỚC khi sửa.

**Số lỗi: 2 NGHIÊM TRỌNG, 9 VỪA, 8 NHẸ.**

## Lỗi

### G2-01 · NGHIÊM TRỌNG · Trang Rủi ro không phải rủi ro của danh mục đang theo dõi, và không nói ra
- Vai: nhà đầu tư. `risk.html` có tiêu đề "Rủi ro của danh mục", ghi "Danh mục hiện tại đi qua các đợt giảm cũ". Thực tế đó là danh mục của **công thức gốc** tại 30/09/2024 (BALL, CL, DVA...; crypto là ADA, DOGE, SUI...). Watchlist đang giữ MCD, TTWO, HONA... (Ridge) và 100% tiền mặt (crypto). Không trùng mã nào với crypto.
- Trang chủ còn mời: "Xem danh mục có thể mất bao nhiêu trong ngày xấu".
- Đề xuất: nói rõ ngay đầu trang đây là danh mục công thức gốc (không được chọn) ở mốc cũ, không phải thứ đang theo dõi.

### G2-02 · NGHIÊM TRỌNG · `paper` và `monitor` văng lỗi khi dữ liệu cũ hơn sổ giả lập
- Vai: tester. Dữ liệu tới 21/12, sổ `paper` có tín hiệu đề ngày 22/12 (khôi phục bản dữ liệu cũ là gặp): cả hai lệnh in `Lỗi (IndexError): single positional indexer is out-of-bounds`, `monitor` dừng giữa chừng, không báo được crypto. `equity.csv` còn lại rỗng nên các lần sau vẫn lỗi.
- Đề xuất: đường vốn rỗng coi như chưa chạy; `paper` báo rõ dữ liệu cũ hơn sổ và không ghi đè.

### G2-03 · VỪA · Watchlist chôn kết luận, lẫn hai ngày, không nói điểm gần như không phân biệt
- Câu "Kết luận của dự án là giữ S&P 500" nằm cuối khung thứ hai. Danh mục giả lập hiện ngay dưới, dễ đọc thành gợi ý mua.
- Tỷ trọng theo tín hiệu 30/09, bảng điểm tính 30/11; 8/14 mã đang giữ không có trong bảng, lời giải thích ở tận cuối.
- 20 mã đầu đều có "hạng dự đoán" 53-54 trên thang 0-100: mô hình gần như không phân biệt, trang không nói.

### G2-04 · VỪA · Trang Kiểm cuối không có kết luận
- Mở ra là commit, hash, bảng 11 cột. Người mới không biết hơn hay thua. "có sửa chưa commit" đọc như gian lận, trong khi D25-D26 ghi chỉ là file ghi chép.
- Màu đường khác trang chủ: công thức gốc cam ở trang chủ, tím ở đây; Ridge xanh thành đỏ.

### G2-05 · VỪA · Dạng số lẫn lộn
Trang chủ viết `+9,0%`, các trang khác `+9.0%`, `24,276.25`; ngay trong watchlist có cả `0.65` và `-0,019`. Người đọc Việt dễ hiểu `435.271` mã (thật là 435 mã) ở `research.html`.

### G2-06 · VỪA · `backtest.html`: chữ sai hoặc gây hiểu lầm
- Mục futures ghi "Cùng giai đoạn" nhưng chạy từ 2020, còn crypto spot ngay trên từ 04/2018; BTC ở hai bảng là 60,5%/năm và 41,9%/năm.
- Bảng crypto có tiêu đề "(cổ phiếu: không áp được...)".
- Sức chứa vốn: crypto lãi -3,2% ở 10 nghìn USD nhưng +10,4% ở 100 triệu, không giải thích (do lệnh không khớp hết, tiền nằm yên).
- "Chia đều" và "Nghịch đảo biến động" của crypto ra đúng một số, không giải thích: 5 coin × trần 20% nên hai cách trùng nhau.
- "Kết luận" là 6 dòng lặp, không có câu chốt.

### G2-07 · VỪA · `models.html` khó đọc
- Biểu đồ cổ phiếu 19 đường, màu lặp: không đọc được đường nào.
- "Đủ điều kiện thay công thức" lặp 6 lần dễ hiểu thành "học máy tốt".
- "Học máy tốt nhất, chia đều" trùng hệt "Ridge, chia đều" mà không nói.
- Mốc ghi "Đạt quy tắc: không"; tham số ở dạng dict Python.

### G2-08 · VỪA · Trang dài không có mục lục, chú giải mở sẵn
`models` 16.000 px, `backtest` 11.000 px trên điện thoại, không có đường tắt. Bảng rộng bị cắt ở mép phải, không có dấu hiệu vuốt ngang.

### G2-09 · VỪA · Watchlist trên điện thoại dài 7.200 px
Mỗi mã một thẻ 14 dòng; so 20 mã gần như không được.

### G2-10 · VỪA · Watchlist không dùng khung chung
Không có thanh điều hướng như 6 trang kia, chỉ một link "← Trang chính"; kiểu chữ, màu cảnh báo khác.

### G2-11 · VỪA · `research.html` không có kết luận
Toàn bảng IC, t-stat. Không câu nào nói "không tín hiệu nào dự báo được".

## Lỗi nhẹ
- G2-12: cảnh báo dùng tên nội bộ (`drawdown`, `PSI mom_12_1`, `ep`).
- G2-13: thiếu file, thông báo lặp hai lần cùng một lời khuyên; `paper`/`monitor` chạy xong cổ phiếu rồi mới chết ở crypto.
- G2-14: lọc watchlist không còn mã nào thì bảng trống, không báo.
- G2-15: không mở thẳng được tab Crypto bằng đường dẫn.
- G2-16: trang chủ "lọc xu hướng" không giải thích; thẻ crypto ghi giảm 60,2% trong khi D17 ghi 59-73% tùy ngày cân.
- G2-17: `risk.html` cột `log_market_cap` là tên biến.
- G2-18: `risk.html` không có câu tóm tắt "đợt xấu cũ mất bao nhiêu".
- G2-19: các trang biểu đồ nặng 5-7 MB (nhúng plotly), tải 1-2 giây; chấp nhận được để mở không cần mạng, không sửa.

## Đã kiểm, không thấy lỗi
- Số giữa index, holdout, watchlist, models, DECISIONS D26-D29, README khớp nhau (+9,0/+26,1; -12,7/-49,4; +3,5/+19,5; 15,2/14,8; 48,5/41,9).
- Tỷ lệ thiếu dữ liệu nêu ở trang chủ khớp `data_quality.md`.
- `holdout` bị từ chối (mã 1); lệnh lạ, thiếu lệnh, tham số lạ trả mã 2; dữ liệu cũ và giảm sâu trả mã 2, không xuất danh mục mới.
- `paper` hai lần cùng ngày cho cùng kết quả.
- Watchlist: tìm, lọc ngành, lọc danh mục/cờ, sắp xếp, đảo chiều, bấm tiêu đề, chuyển tab chạy đúng. Không trang nào lỗi JavaScript.

## Ghi nhận (không phải lỗi, không sửa)
- Với cấu hình hiện tại, "nghịch đảo biến động" của công thức gốc crypto không khác "chia đều" (trần 20% × 5 coin). Sổ lần thử đếm cả hai: đếm dư, tức thận trọng hơn.

## Kết luận vai người dùng khó tính
Con số trung thực và khớp nhau; trang chủ trả lời được trong 2 phút. Chưa đạt ở trang con: dễ tưởng Rủi ro và Watchlist là khuyến nghị cho danh mục thật, và phần lớn trang không tự nói kết luận.
