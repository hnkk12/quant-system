# L2 học sâu: cấu hình khóa (ghi TRƯỚC khi xem bất kỳ kết quả nào trên dữ liệu thật)
Đã chạy trước khi khóa: thống kê độ phủ dữ liệu (`du_lieu.csv`) và đo tốc độ GPU trên mục tiêu đã xáo. Chưa tính IC hay danh mục nào.

## Dữ liệu và mục tiêu
- Mẫu: phiên cuối mỗi tháng 01/2006-11/2024, thành viên S&P 500 đúng ngày và có giá. Giá cắt trước 24/12/2024.
- Tín hiệu dùng giá tới close phiên t, hồ sơ có `filed < t`. Lãi tính từ close t+1 tới close t+1+21 (1 tháng) hoặc t+1+63 (3 tháng) phiên; rời sàn giữa chừng lấy giá cuối.
- Mục tiêu: hạng trong ngày của (lãi - trung vị ngành cùng ngày; ngành dưới 5 mã thì trừ trung vị vũ trụ).
- 40 đặc trưng bảng (giá 9, giá thêm 5, phần dư FF5/PCA 3, tài chính 11, sự kiện 12; danh sách ở `hoc_sau.STATIC`), đổi thành hạng từng ngày, thiếu = giữa (LightGBM giữ thiếu). Đặc trưng phủ dưới 30% ở đoạn học của năm nào thì bỏ khỏi năm đó.
- Chuỗi 250 phiên × 3 kênh: lãi ngày, biên độ cao-thấp, khối lượng so trung bình 60 phiên; mỗi kênh là vị trí so với các thành viên CỦA NGÀY ĐÓ.

## Cuốn chiếu
- Học lại mỗi năm, cửa sổ mở rộng từ 01/2006. Năm Y dự đoán tín hiệu 12/(Y-1)-11/Y. TÌM Y=2011-2017, KIỂM Y=2018-2024.
- Mẫu học phải có nhãn 3 tháng kết thúc không muộn hơn tín hiệu test đầu. Dừng sớm bằng 12 tháng cuối của đoạn học (trước khoảng trống); giữa học trong và kiểm định cũng có khoảng trống như vậy. Mạng không học lại sau dừng sớm (như Gu-Kelly-Xiu). Ridge, LightGBM học trên cả đoạn học, không dừng sớm.

## Mô hình (15 cấu hình; mỗi cấu hình ra điểm 1 tháng và 3 tháng)
| Loại | A | B | C |
|---|---|---|---|
| Ridge | alpha 1000 | 100 | 10000 |
| LightGBM (200 cây, lấy mẫu cột 0,5, dòng 0,7) | 15 lá, lr 0,02, tối thiểu 1000 | 7 lá, 0,02, 1000 | 31 lá, 0,05, 200 |
| MLP 32-16-8, BatchNorm, ReLU | L1 1e-5 | bỏ nút 0,2, L1 1e-4 | 128-64-32, bỏ nút 0,5, L1 1e-5 |
| GRU 48 | chuỗi + bảng | chỉ chuỗi | |
| TCN 32 kênh, 6 khối giãn cách 1-32 | chuỗi + bảng | chỉ chuỗi | |
| Transformer 2 lớp, 4 đầu, rộng 32, mỗi từ 5 phiên | chuỗi + bảng | chỉ chuỗi | |
- Mạng: hai đầu ra (1, 3 tháng), MSE trên hạng, AdamW lr 1e-3, phạt trọng số 1e-3, lô 1024, dừng sớm 5 epoch, tối đa 100 (MLP) hoặc 30 epoch, cắt gradient 1, bỏ nút 0,2 ở mô hình chuỗi. Mô hình chuỗi chạy GPU với bf16 (nhanh hơn 1,6 lần); MLP chạy CPU.
- 5 seed (0-4) cho mọi loại trừ Ridge. Điểm của mô hình = trung bình hạng của 5 seed.

## Danh mục
- 50 công ty lớn (`portfolio.core.weights`, vốn hóa đúng ngày, một mã mỗi công ty). Tỷ trọng ∝ vốn hóa × exp(k·z), z = hạng điểm trong 50 mã trải đều -1..1, **k = ln 2** (điểm cao nhất gấp đôi, thấp nhất còn nửa), trần 10%, thiếu điểm thì z = 0.
- Điểm 1 tháng cân mỗi tháng; điểm 3 tháng cân mỗi quý. Khớp close t+1, phí 10 và 20 bps. Mốc: chính lõi 50 không nghiêng, cùng ngày cân.
- Phép thử thống kê: `bootstrap_sharpe` theo cặp, khối 21 phiên.

## Hai phép thử giả (trên đoạn TÌM, cấu hình A của mọi loại, chạy trước dữ liệu thật)
- `xao`: hoán vị lãi giữa các mã trong từng ngày. Đạt khi |t| của IC trung bình dưới 2 ở mọi loại (12 phép thử, cho phép 1 lệch tới 2,5).
- `cai`: phát lại cùng các mức lãi theo thứ tự ứng với tín hiệu ẩn (trung bình hạng lãi ngày 126 phiên) có IC 0,03. Đạt khi mô hình có IC dương và t > 2 với nhãn cài.
- Mạng chuỗi 3 seed; loại chạy bằng CPU và MLP 5 seed. IC của chính tín hiệu ẩn báo kèm làm trần.

## Chọn và mở KIỂM
1. Mỗi loại lấy MỘT cấu hình: IC trung bình đoạn TÌM cao nhất (trung bình của 1 và 3 tháng, toàn vũ trụ).
2. 6 loại × 2 kỳ = 12 ứng viên. Chỉ giữ ứng viên có chênh Sharpe (nghiêng - không nghiêng, phí 10 bps) dương ở TÌM; xếp theo t Newey-West của IC toàn vũ trụ; khóa tối đa 3 bản, thiếu thì khóa ít hơn.
3. Bản trung bình (hạng trung bình của 6 loại, cấu hình ở bước 1, điểm 3 tháng, cân quý) luôn vào KIỂM.
4. Ghi `KHOA.json` rồi mới học các năm 2018-2024; mở KIỂM một lần. p một phía hiệu chỉnh Holm trên mọi bản vào KIỂM.
5. Độ bền (chỉ báo cáo, không chọn lại): k {0,35; 1,0}, trần {5%, 15%}, phí 20 bps, trễ 5 phiên, số mã {30, 100}.
IC trên 0,05 ở bất kỳ đâu: dừng, tìm lỗi nhìn trước, rồi mới viết báo cáo.

## Nguồn cho cấu hình
- Gu, Kelly, Xiu (2020), Avramov, Cheng, Metzker (2023): chỉ đọc được tóm tắt và trích đoạn tìm kiếm; bản đầy đủ NBER từ chối tải tự động. Kiến trúc 32-16-8, BatchNorm, L1, dừng sớm, nhiều seed lấy theo hiểu biết sẵn có về bài, KHÔNG đối chiếu được với phụ lục.

## Bổ sung sau khi xem phép thử giả, TRƯỚC khi xem kết quả trên dữ liệu thật
- Lần gieo đầu của `xao`: 11/12 đạt |t| < 2, GRU 3 tháng t = -2,58, vượt mức 2,5 đã đăng ký. Lần gieo đầu của `cai`: 6/6 loại tìm ra tín hiệu ở kỳ 1 tháng, chỉ 1/6 ở kỳ 3 tháng.
- Mọi loại dùng chung một lần gieo nên không độc lập. Thêm các lần gieo mới (Ridge, LightGBM, MLP 20 lần; GRU 8 lần; mỗi lần 1 seed) để phân biệt may rủi với lệch hệ thống. Không đổi mô hình, đặc trưng, k hay luật chọn.

## Dừng học sâu, TRƯỚC khi chấm bất kỳ mô hình nào trên dữ liệu thật
- Thấy máy học là đủ cho bài này. Dừng khi TCN còn dở. MLP, GRU, Transformer đã học xong đoạn TÌM nhưng KHÔNG được chấm; không có kết luận nào về chúng.
- Còn lại 2 loại: Ridge, LightGBM (6 cấu hình). Luật chọn giữ nguyên, thu lại thành 2 loại × 2 kỳ = 4 ứng viên; bản trung bình là trung bình của 2 loại. Danh mục, phí, Holm, độ bền không đổi.

## Sự cố khi mở KIỂM
Lần chạy `kiem` đầu tiên dừng vì lỗi trùng tên tham số ở phần độ bền, sau khi ghi `DA_MO_KIEM.txt` nhưng trước khi in hay lưu bất kỳ số nào. Sửa đúng lỗi đó, xóa dấu mở và chạy lại một lần; cấu hình, bản khóa và luật không đổi.
