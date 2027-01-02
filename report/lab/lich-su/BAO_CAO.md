# L1 `lich-su`: công ty lớn và nghiêng nhân tố, lịch sử dài và ngoài Mỹ

Dữ liệu tháng, dừng ở 11/2024. Lãi tính bằng USD. Sharpe là lãi vượt lãi suất phi rủi ro chia biến động, quy năm.

## Kết luận
1. **Ôm công ty lớn nhất không phải lợi thế lâu dài.** Nhóm 10% lớn nhất ở Mỹ 07/1926-11/2024 lãi 10,0%/năm, thị trường 10,3%; Sharpe 0,447 so 0,450. Giữ 10 năm thì 67% số kỳ trượt thua thị trường. Phần hơn đến theo giai đoạn: có ở 1980s, 1990s và từ 2011 (đúng kỳ đo lõi 50), mất ở 1940s, 1960s, 1970s và 2000s.
2. **Không bản nghiêng nhân tố nào đủ chuẩn thay lõi 50.** Bản tốt nhất ngoài mẫu là `ca_bon` (chia đều đà tăng, lợi nhuận, giá trị, đầu tư thận trọng). Nó hơn thị trường ở cả bốn vùng ngoài Mỹ, nhưng chỉ 0,3-1,3 điểm %/năm, p sau Holm thấp nhất 0,24, và khi phí gấp đôi thì 3/4 vùng thua thị trường.
3. **ML dự báo được một ít nhân tố nào chạy tháng sau, nhưng phí ăn hết.** Ridge có IC 0,057 (t 3,5) ở KIỂM. Danh mục lại kém cách đơn giản "ôm đều mọi nhân tố" (Sharpe 0,36 so 0,73).

**Đề cử thay lõi 50: không có.** `ca_bon` cũng không đủ điều kiện theo dõi giả lập, vì trượt điều kiện (2).

## L1a. Đo công ty lớn (chưa trừ phí)
| Nhóm | Kỳ | CAGR | Thị trường | Sharpe | Thị trường | Giảm sâu | Thị trường |
|---|---|---|---|---|---|---|---|
| Mỹ, 10% lớn nhất | 07/1926-11/2024 | 10,0% | 10,3% | 0,447 | 0,450 | 82,0% | 83,7% |
| Mỹ, 10% lớn nhất | 07/1963-12/2004 | 10,0% | 10,8% | 0,334 | 0,371 | 49,1% | 46,5% |
| Mỹ, 10% lớn nhất | 01/2005-11/2024 | 10,9% | 10,7% | 0,675 | 0,639 | 48,9% | 50,3% |
| Developed ex US, Big | 07/1990-11/2024 | 5,5% | 5,5% | 0,254 | 0,255 | 55,8% | 55,9% |
| Europe, Big | như trên | 7,0% | 7,0% | 0,334 | 0,333 | 58,5% | 59,0% |
| Japan, Big | như trên | 2,2% | 2,2% | 0,070 | 0,075 | 59,9% | 58,1% |
| Asia Pacific ex Japan, Big | như trên | 8,5% | 8,2% | 0,384 | 0,371 | 58,9% | 60,0% |

- "Big" ngoài Mỹ của French là 90% vốn hóa, nên **gần như chính là thị trường**. Phần đo này nói rất ít về "50 công ty lớn nhất". Tôi đo thêm ngũ phân vị lớn nhất (`me5`, ngoài đăng ký): kết quả tương tự.
- Mỹ, 10% lớn nhất, tách quanh 2011 (tách sau khi biết kỳ của lõi 50, chỉ để mô tả): 07/1926-04/2011 kém thị trường 0,5 điểm %/năm; 05/2011-09/2024 hơn 1,0 điểm %.

Xác suất thua thị trường của nhóm 10% lớn nhất ở Mỹ:

| Giữ | Kỳ trượt chồng lấn | Kỳ rời nhau (số kỳ) | Bootstrap khối 24 tháng |
|---|---|---|---|
| 1 năm | 54% | 55% (98) | 53% |
| 3 năm | 51% | 53% (32) | 55% |
| 5 năm | 55% | 47% (19) | 57% |
| 10 năm | 67% | 56% (9) | 62% |

Theo thập kỷ, CAGR nhóm này so với thị trường (%): 1920s 19,7/16,8; 1930s -0,1/-0,3; 1940s 8,0/9,5; 1950s 18,4/18,3; 1960s 6,9/8,3; 1970s 4,7/6,1; 1980s 17,2/16,9; 1990s 19,2/18,0; 2000s -2,3/-0,4; 2010s 13,6/13,6; 2020s 16,6/15,3.

## L1b. Nghiêng nhân tố trong cổ phiếu lớn
TÌM (Mỹ 07/1963-12/2004, phí 10 bps). Thị trường: CAGR 10,8%, Sharpe 0,371.

| Bản | CAGR | Sharpe | | Bản | CAGR | Sharpe |
|---|---|---|---|---|---|---|
| **gia_tri (khóa)** | 14,1% | 0,554 | | da_tang+loi_nhuan | 12,6% | 0,470 |
| **ca_bon (khóa)** | 13,2% | 0,523 | | 50tt+ca_bon | 12,0% | 0,449 |
| than_trong | 13,1% | 0,509 | | 50tt+da_tang+loi_nhuan | 11,7% | 0,425 |
| da_tang | 13,7% | 0,507 | | loi_nhuan | 11,4% | 0,408 |

KIỂM, mở một lần, đúng hai bản. Chênh so với thị trường cùng vùng; phí Mỹ 10 bps, ngoài Mỹ 20 bps:

| Bản, vùng | CAGR | Thị trường | Chênh Sharpe [95%] | p một phía | p Holm (10 phép) | Chênh CAGR khi phí x2 |
|---|---|---|---|---|---|---|
| ca_bon, Mỹ 2005-11/2024 | 10,9% | 10,7% | +0,008 [-0,08; 0,12] | 0,46 | 1,00 | -0,2 |
| ca_bon, Developed ex US | 6,2% | 5,9% | +0,023 [-0,03; 0,07] | 0,21 | 1,00 | -0,3 |
| ca_bon, Europe | 7,8% | 7,4% | +0,024 [-0,03; 0,08] | 0,19 | 1,00 | -0,3 |
| ca_bon, Japan | 2,8% | 2,5% | +0,016 [-0,04; 0,07] | 0,29 | 1,00 | -0,3 |
| ca_bon, Asia Pacific ex Japan | 10,0% | 8,8% | +0,063 [0,00; 0,13] | 0,02 | 0,24 | +0,6 |
| gia_tri, Mỹ 2005-11/2024 | 9,0% | 10,7% | -0,187 [-0,42; 0,07] | 0,93 | 1,00 | -1,9 |
| gia_tri, Developed ex US | 6,6% | 5,9% | +0,025 [-0,11; 0,16] | 0,36 | 1,00 | +0,3 |
| gia_tri, Europe | 7,3% | 7,4% | -0,035 [-0,16; 0,09] | 0,72 | 1,00 | -0,6 |
| gia_tri, Japan | 4,5% | 2,5% | +0,109 [-0,05; 0,27] | 0,09 | 0,81 | +1,7 |
| gia_tri, Asia Pacific ex Japan | 10,6% | 8,8% | +0,044 [-0,07; 0,16] | 0,23 | 1,00 | +1,4 |

- **Trước phí** `ca_bon` hơn thị trường ở cả bốn vùng ngoài Mỹ với p từ 0,001 đến 0,035 (chưa hiệu chỉnh). Tín hiệu có thật thì cũng nhỏ. Phí hòa vốn: Mỹ 15 bps, Developed ex US 31, Europe 32, Japan 30, Asia Pacific 57.
- Phần hơn nhạt dần. Gộp ba vùng rời nhau (đo thêm): 11/1990-03/2011 hơn 1,1 điểm %/năm, 04/2011-11/2024 hơn 0,1.
- Lân cận của `ca_bon`: Sharpe hơn thị trường ở 87,5% ô (Mỹ chỉ 50%). `gia_tri`: 50%.
- Số năm cần để chứng minh phần hơn của `ca_bon` (5% một phía, sức mạnh 80%): 55 năm ở Asia Pacific, khoảng 250-780 năm ở ba vùng kia. Ta có 34 năm.
- So lõi 50 cùng kỳ 05/2011-09/2024: lõi 50 lãi 14,9%/năm, Sharpe 0,958; `ca_bon` 13,3%, 0,835; `gia_tri` 11,6%, 0,596. Đường lõi 50 lấy từ `report/methods_N7_curves.csv`, cột `c`, tôi chưa tính lại.

| Điều kiện thay lõi 50 | ca_bon | gia_tri |
|---|---|---|
| (1) chọn chỉ bằng TÌM | đạt | đạt |
| (2) hơn lõi 50 cả Sharpe và CAGR | **trượt** | **trượt** |
| (3) p Holm < 0,10 | trượt | trượt |
| (4) phí x2, trễ 5 phiên, 75% lân cận | trượt vì phí x2; trễ **không kiểm được** | trượt |
| (5) `kiem-thu` tính lại | chưa | chưa |

## L1c. Chọn nhân tố bằng ML (long-short, không mua trực tiếp được)
Nguồn OSAP bản 10/2026, danh mục ép cân theo vốn hóa. Vũ trụ chính chỉ gồm nhân tố **đã công bố trước năm dự báo**: trung bình 22 nhân tố ở TÌM, 154 ở KIỂM. TÌM thật sự bắt đầu 1986, khi đủ 10 nhân tố đã công bố.

| Bản khóa | IC TÌM (t) | IC KIỂM 2000-11/2024 (t) | Sharpe 1/3 tốt nhất, KIỂM | Ôm đều, KIỂM | p một phía |
|---|---|---|---|---|---|
| Đà tăng nhân tố 12 tháng | 0,085 (2,4) | 0,049 (2,9) | 0,34 | 0,73 | 0,98 |
| Ridge (alpha 10000) | 0,133 (4,6) | 0,057 (3,5) | 0,36 | 0,73 | 0,99 |
| MLP 32-16, 5 seed | 0,113 (3,9) | 0,040 (2,7) | 0,23 (seed: 0,23-0,37) | 0,73 | 1,00 |

- Vì sao IC dương mà vẫn thua: nhóm cao trừ nhóm thấp của Ridge lãi 4,5%/năm trước phí, phí đổi nhân tố cũng 4,5%. Ngay trước phí, 1/3 tốt nhất (0,68) vẫn dưới ôm đều (0,76), vì mất đa dạng hóa. Chưa tính phí nội bộ từng nhân tố, nên thực tế còn tệ hơn.
- IC của Ridge từ 2010 còn 0,039 (t 2,0). Mạng nơ-ron không hơn Ridge.
- Dùng cả nhân tố chưa công bố thì "ôm đều" có Sharpe 1,71 ở TÌM; chỉ dùng nhân tố đã công bố thì là -0,18. **Hai kỳ bắt đầu khác nhau (1975 và 1986)**, nhưng chênh lệch này cho thấy nhìn trước làm đẹp số tới mức nào.
- Đổi sang bảng lọc cổ phiếu dưới phân vị 20 NYSE: kết luận không đổi.
- Phép thử giả: xáo mục tiêu, IC 0,000 (Ridge) và -0,007 (MLP). Cài hệ số 0,03 (IC tối đa 0,025): Ridge tìm ra 0,023, **MLP gần như bỏ sót** (0,007, t 1,7). Cài 0,10: cả hai tìm ra. Phần này MLP chỉ chạy 1 seed.

## Tự kiểm (`tu_kiem.csv`)
- Khớp bài báo Fama-French 2012, bảng 1, 11/1990-03/2011: Europe thị trường 0,56%/tháng, tôi tính 0,54; đà tăng 0,92 và 0,91. Japan -0,12 và 0,08, khớp cả hai. Asia Pacific 0,86 và 0,89; 0,69 và 0,67.
- Thị trường Mỹ gộp theo năm lệch bảng năm của French tối đa 0,05 điểm %. `ca_bon` tính tay lệch mã dưới 0,05 điểm %/năm.
- Không lệch tháng: tương quan cao nhất ở độ lệch 0. Rổ đà tăng của file ngày và file tháng chỉ tương quan 0,992 (có lẽ do bản ngày lập lại mỗi phiên).
- 11 test ở `tests/test_lab_lich_su.py`: đọc nhầm khối, mã thiếu, cắt ngày, phí tính tay, không nhìn trước.
- Đã sửa trong lúc làm: bảng 25 ô ngoài Mỹ có dấu cách ở đầu dòng tiêu đề nên bị bỏ sót; MLP nhận sai tham số. Cả hai làm chương trình dừng, không tạo ra số sai.

## Điều chưa chắc
- **Vòng quay là giả định** (đà tăng 300%/năm, phần khác 100%). Kết luận của `ca_bon` nhạy với số này. Mốc thị trường không bị trừ phí.
- Mỹ 2005-2024 đã bị nhìn (họ G trước đây chạy đúng `ca_bon`). Các nhân tố này cũng đã được công bố, nên KIỂM 2 sạch với dự án chứ không sạch với giới nghiên cứu.
- Developed ex US chứa ba vùng kia, nên bốn vùng không phải bốn bằng chứng độc lập.
- French và OSAP là bản tải 10/2026, có thể đã sửa số quá khứ.
- PBO của 8 bản ở TÌM: 0,27 (Sharpe), 0,14 (lãi vượt thị trường).

## Cấu hình khóa để tính lại
`KHOA_L1b.json`, `KHOA_L1c.json`. `ca_bon` = 25% mỗi ô BIG HiPRIOR, BIG HiOP, BIG HiBM, BIG LoINV (bảng 2x3, cân theo vốn hóa), cân lại mỗi tháng; phí = vòng quay x 2 x bps, cộng phí cân lại giữa rổ.
Chạy: `python -m lab.lich_su do|tim|kiem`, `python -m lab.lich_su_ml tim|gia|kiem|soi`, `python -m lab.lich_su_them`, `python -m lab.lich_su_kiem`. L1c dùng lại điểm trong `.cache/lab_lich-su/`; muốn tính từ đầu thì xóa file parquet ở đó.

## Nguồn
- [Thư viện Kenneth French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
- [Open Source Asset Pricing](https://www.openassetpricing.com/data/), [bản 10/2026](https://huggingface.co/datasets/OpenSourceAP/CrossSection)
- [Fama & French 2012, Size, value, and momentum in international stock returns](https://www.johnhcochrane.com/s/Fama_French_size_value_momentum_JFE.pdf) (đọc phần mô tả và bảng 1)
