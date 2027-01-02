# M. Cách quỹ lớn gộp nhiều tín hiệu yếu: tài liệu đã đọc

Cột "Đọc tới đâu" ghi rõ để không lẫn số đọc từ toàn văn với số trong tóm tắt.

| Nguồn | Con số hoặc cách làm | Đọc tới đâu | Dùng vào đâu |
|---|---|---|---|
| [MSCI Barra USE4, Methodology Notes 2011](https://www.top1000funds.com/wp-content/uploads/2011/09/USE4_Methodology_Notes_August_2011.pdf) | Lãi = thị trường + ngành + phong cách + phần riêng, hồi quy mỗi ngày, trọng số căn bậc hai vốn hóa, tổng lãi ngành theo vốn hóa bằng 0. Bản ngắn: nửa đời biến động 84 phiên, tương quan 504, trễ 5 và 2, chỉnh theo chế độ biến động 42; phần riêng 84, trễ 5, co về nhóm vốn hóa q = 0,1 | Toàn văn | Bước 1 |
| [101 Formulaic Alphas (WorldQuant cho phép công bố)](https://arxiv.org/pdf/1601.00991) | 101 tín hiệu, tương quan từng cặp trung bình 15,9%, trung vị 14,3%; giữ 0,6 tới 6,4 ngày; Sharpe từng tín hiệu 1,24 tới 4,16 CHƯA trừ phí, 2010-2013 | Toàn văn | Bộ tín hiệu |
| [Kakushadze, How to Combine a Billion Alphas](https://doi.org/10.48550/arXiv.1603.05937) | Chuẩn hóa chuỗi lãi từng tín hiệu, hồi quy lãi kỳ vọng lên chuỗi đã khử trung bình, tỷ trọng = phần dư / độ lệch chuẩn | Thân bài phần đầu | Cách gộp C5 |
| [Kozak, Nagel, Santosh, Shrinking the Cross-Section](https://www.nber.org/papers/w24070) | Co mạnh các thành phần ít biến động, mức co chọn bằng kiểm định chéo | Tóm tắt | Cách gộp C4 |
| [AQR, Craftsmanship Alpha](https://www.aqr.com/insights/research/journal-article/craftsmanship-alpha-an-application-to-style-investing) | Gộp điểm ở từng mã trước rồi mới dựng danh mục; trung hòa thị trường và ngành; giữ biến động đều (ví dụ 5%/năm). Danh mục giá trị thô chỉ có 32% rủi ro đến từ chọn mã. Hai phong cách Sharpe 0,5 tương quan -0,5 gộp lại được khoảng 1,0 (ví dụ của họ, không phải thành tích) | Toàn văn | Thiết kế chung |
| [Gârleanu, Pedersen, Dynamic Trading](https://www.nber.org/papers/w15205) | Đi từng phần về phía mục tiêu, ưu tiên tín hiệu lâu phai. Hàng hóa: tối ưu bỏ qua phí Sharpe 0,83 trước phí thành -9,84 sau phí; bản có tính phí 0,62 còn 0,58 | Toàn văn | Bước 2 |
| [Novy-Marx, Velikov, Taxonomy of Anomalies](https://www.nber.org/papers/w20721) | Đa số tín hiệu quay vòng dưới 50%/tháng còn lãi sau phí; trên mức đó ít cái còn | Tóm tắt | Bước 2 |
| [DeMiguel và cộng sự 2020](https://eprints.lancs.ac.uk/id/eprint/133724) | Gộp nhiều đặc trưng làm lệnh bù trừ nhau: số đặc trưng có ích tăng từ 6 lên 15 khi tính phí | Tóm tắt | Lý do gộp trước khi giao dịch |
| [Chen, Velikov, bản 2020 của Fed](https://www.federalreserve.gov/econres/feds/files/2020039pap.pdf), [bản đăng 2023](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/zeroing-in-on-the-expected-returns-of-anomalies/945133D5A3ECEEAF466AEE91551FD225) | Sau phí và sau khi công bố, tín hiệu trung bình còn 4 điểm cơ bản/tháng; cái mạnh nhất tối đa 10; gộp lại khoảng 20 | Bản 2020 toàn văn, bản 2023 tóm tắt | Mức kỳ vọng thực tế |
| [McLean, Pontiff 2016](https://www.gwern.net/doc/economics/2016-mclean.pdf) | 97 tín hiệu: lãi giảm 26% ngoài mẫu, 58% sau khi công bố | Tóm tắt | Mức kỳ vọng thực tế |
| [Luật cơ bản, tài liệu CFA](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/analysis-active-portfolio-management) | Hiệu quả = tài đoán x căn bậc hai số lần cược ĐỘC LẬP x phần chuyển được vào danh mục | Tóm tắt | Đo số tín hiệu độc lập thật |

Không tìm được tài liệu công khai mà Two Sigma, Citadel, D.E. Shaw hay Renaissance tự viết về công thức gộp. Con số "Medallion đúng 50,75%" lấy từ sách của Zuckerman qua nguồn thứ cấp nên không dùng để thiết kế.

**Kỳ vọng ghi trước khi chạy:** 20 điểm cơ bản/tháng là khoảng 2,4%/năm. Với biến động 6%/năm, Sharpe khoảng 0,4 đã là tốt so với tài liệu. Kết quả trên 1,0 phải coi là dấu hiệu lỗi và kiểm lại trước.
