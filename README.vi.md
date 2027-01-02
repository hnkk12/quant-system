<div align="center">

[English](README.md) | **Tiếng Việt**

<img src="docs/banner.svg" alt="Quant System: nghiên cứu cổ phiếu dựa trên bằng chứng" width="100%">

# Quant System: nghiên cứu cổ phiếu dựa trên bằng chứng

**Hệ thống chạy trên máy cá nhân, biến dữ liệu miễn phí thành một danh mục cổ phiếu S&P 500 cụ thể, rồi cố hết sức tìm chỗ sai của chính nó.**

*Thiết kế và phát triển bởi **[Hà Nam Khang](https://www.linkedin.com/in/hnkk12/)***

<br>

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
<img src="https://img.shields.io/badge/pandas-3.1-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/LightGBM-4.7-02569B?style=for-the-badge" alt="LightGBM">
<img src="https://img.shields.io/badge/Plotly-7.2-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">

<img src="https://img.shields.io/badge/Th%E1%BB%8B%20tr%C6%B0%E1%BB%9Dng-S%26P%20500%20%2B%20Crypto-257DE0?style=flat-square" alt="Thị trường">
<img src="https://img.shields.io/badge/C%C3%A2n%20l%E1%BA%A1i-m%E1%BB%97i%20qu%C3%BD-7D8592?style=flat-square" alt="Cân lại mỗi quý">
<img src="https://img.shields.io/badge/%C4%90%C3%A3%20th%E1%BB%AD-465%20b%E1%BA%A3n-6A4CE2?style=flat-square" alt="Đã thử 465 bản">
<img src="https://img.shields.io/badge/Test-319%20%C4%91%E1%BA%A1t-2EA043?style=flat-square&logo=pytest&logoColor=white" alt="319 test đạt">
<img src="https://img.shields.io/badge/D%E1%BB%AF%20li%E1%BB%87u-100%25%20mi%E1%BB%85n%20ph%C3%AD-12AF9F?style=flat-square" alt="Dữ liệu miễn phí">
<img src="https://img.shields.io/badge/Tr%E1%BA%A1ng%20th%C3%A1i-Ch%E1%BB%89%20nghi%C3%AAn%20c%E1%BB%A9u-EC3333?style=flat-square" alt="Chỉ nghiên cứu, không đặt lệnh thật">

<br>

[Điểm chính](#-điểm-chính) ·
[Danh mục](#-danh-mục) ·
[Kết quả](#-kết-quả) ·
[Cố phá ý tưởng](#-cố-phá-ý-tưởng) ·
[Rủi ro](#%EF%B8%8F-rủi-ro) ·
[Kiến trúc](#%EF%B8%8F-kiến-trúc) ·
[Bắt đầu](#-bắt-đầu) ·
[Giới hạn](#-giới-hạn-đã-biết)

</div>

---

> **Nói thẳng kết quả:** đã thử 465 bản và **chưa bản nào chứng minh được là hơn việc chỉ nắm chỉ số**. Vì vậy hệ thống đề xuất 50 công ty lớn nhất nước Mỹ và ghi rõ là *"ngang S&P 500"*, không phải tốt hơn.

## ✨ Điểm chính

<table>
<tr>
<td width="50%" valign="top">

### 🔬 Kỷ luật nghiên cứu
- Luật và ứng viên được **ghi lại trước** khi xem kết quả
- **24 tháng dữ liệu cuối chỉ mở đúng một lần**, không dùng lại
- Mọi ứng viên đều ghi vào sổ [`experiments.csv`](experiments.csv)
- Có **test chống nhìn trộm tương lai**, bắt được cả engine cố ý gian lận

</td>
<td width="50%" valign="top">

### 🧮 Mô hình và thống kê
- Ridge, LightGBM, ElasticNet, GARCH, HAR, Kalman, Markov, HRP, CVaR
- Gộp **276 tín hiệu yếu đã công bố** theo năm cách; thực ra chỉ bằng khoảng 9 tín hiệu độc lập
- Bootstrap theo khối cho Sharpe, hiệu chỉnh Holm, Deflated Sharpe, PBO, SPA
- **Thị trường giả** để đo quy trình tự lừa mình bao nhiêu lần

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🛡️ Rủi ro
- **Mô hình rủi ro nhân tố kiểu Barra** tách lãi lỗ và rủi ro theo thị trường, ngành, kiểu công ty, chọn mã
- Bộ tối ưu trừ phí, có giới hạn ngành, beta và từng mã
- Dự báo dao động bằng HAR cho từng mã và cả danh mục
- Phần rủi ro từng mã góp, beta, VaR, thử lại các đợt sập cũ
- Khoảng kết quả 12 tháng, luôn ghi kèm giả định

</td>
<td width="50%" valign="top">

### 🖥️ Trang web
- File HTML ngoại tuyến: bấm đúp là mở, **không cần máy chủ**
- Bản đồ danh mục, biểu đồ từng mã, nền sáng và tối, xem được trên điện thoại
- Trang hằng ngày với ba sổ giả lập và **sổ thành tích khóa bằng chuỗi băm**, sửa dòng cũ là phát hiện được
- Mỗi kết luận đều dẫn tới bằng chứng

</td>
</tr>
</table>

---

## 🎯 Danh mục

| Quy tắc | Giá trị |
|---|---|
| **Phạm vi** | Thành viên S&P 500 tại đúng ngày đó |
| **Chọn mã** | 50 công ty vốn hóa lớn nhất, mỗi công ty một mã |
| **Tỷ trọng** | Theo vốn hóa, **trần 10%** một mã |
| **Cân lại** | Mỗi quý, mua bán ở phiên sau ngày cuối quý |
| **Đòn bẩy** | Không |

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/mua-gi-dark.png">
<img src="docs/images/mua-gi-light.png" alt="Trang Mua gì: các ô tóm tắt và bản đồ 50 mã, ô to là nhiều vốn, đậm là dao động mạnh" width="100%">
</picture>

<sub>Ô to là nhiều vốn, xanh đậm là dự báo dao động mạnh.</sub>

---

## 📊 Kết quả

Backtest từ 04/2011 tới 09/2024, cân lại mỗi quý, phí 0,1% mỗi lần giao dịch, chưa trừ thuế.

| | Lãi mỗi năm | Dao động | Sharpe | Giảm sâu nhất |
|---|:-:|:-:|:-:|:-:|
| 🔵 **50 công ty lớn nhất (đang dùng)** | **15,0%** | 17,7% | **0,82** | -29,8% |
| ⚪ S&P 500 | 13,6% | 17,3% | 0,76 | -33,8% |
| 🟠 Chỉ mua mã tăng trưởng | 5,9% | 16,2% | 0,36 | -32,2% |

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/backtest-dark.png">
<img src="docs/images/backtest-light.png" alt="10.000 USD từ 2011 với 50 công ty lớn, S&P 500 và nhóm mã tăng trưởng" width="100%">
</picture>

> **Vì sao ghi "ngang" mà không ghi "hơn"?** Khoảng tin cậy 95% của chênh lệch Sharpe là **-0,07 đến +0,16**. Khoảng này còn chứa 0, nên phần hơn có thể chỉ là may.

<details>
<summary><b>🔒 Đề thi cuối: 24 tháng để riêng (chỉ mở một lần)</b></summary>

<br>

Kết quả của các mô hình đã chọn **trước** khi mở đoạn này:

| 24 tháng để riêng | Tổng lãi | Mốc so sánh |
|---|:-:|:-:|
| Cổ phiếu: Ridge + tối ưu danh mục | +9,0% | S&P 500: **+26,1%** |
| Crypto: BTC + ETH lọc 200 ngày | **-12,7%** | BTC: -49,4% |

Mô hình cổ phiếu thua chỉ số nên không được dùng để dựng danh mục. Công thức gốc đơn giản lãi +47,8% ở đoạn này, nhưng trước đó thua rõ trong 2015-2024; chọn nó lúc này là phá đúng lý do phải để riêng dữ liệu. Quy tắc 50 công ty được chốt **sau** khi đoạn này đã mở, nên không được chấm điểm trên đó.

</details>

---

## 🧪 Cố phá ý tưởng

| Câu hỏi | Phép thử | Trả lời |
|---|---|---|
| Lợi thế có thật không? | Nhóm 10% công ty lớn nhất ở Mỹ, 1926-2024 | ❌ **10,0%/năm so với 10,3%** của thị trường; giữ 10 năm thì thua 67% số lần |
| Có dễ vỡ không? | 63 ngày cân khác nhau, phí gấp 5, mua trễ 21 phiên (đổi từng thứ một) | ✅ Lãi vẫn trong khoảng 15,2-15,5%/năm |
| Có phụ thuộc vài mã không? | Bỏ 5 mã góp nhiều nhất | ⚠️ Lãi giảm từ 15,4% còn **11,6%** |
| Máy học có chia vốn tốt hơn không? | Ridge và LightGBM trên 40 đặc trưng | ❌ Sharpe chỉ **+0,005**, phí gấp đôi thì âm |
| Nghiêng theo nhân tố có giúp không? | Đà tăng, lợi nhuận, giá trị, đầu tư | ❌ Không đủ chắc; phí gấp đôi thì thua ở 3/4 vùng |
| Quy trình có tự lừa mình không? | 352 chiến lược vô dụng trên thị trường giả | 99,7% số lần có bản trông như thắng, chỉ **1,7%** qua được luật |

<sub>Các dòng độ bền dùng bản tính lại độc lập từ 01/2011 tới 12/2024, nên mức gốc là 15,4% thay vì 15,0%.</sub>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/lich-su-dark.png">
<img src="docs/images/lich-su-light.png" alt="Nhóm công ty lớn nhất nước Mỹ so với cả thị trường từ 1926" width="100%">
</picture>

<sub>Đường đi lên là lúc công ty lớn hơn thị trường. Quãng đẹp gần đây không phải quy luật.</sub>

<details>
<summary><b>🎲 May rủi: 2.000 danh mục ngẫu nhiên và cỗ máy báo nhầm</b></summary>

<br>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/ngau-nhien-dark.png">
<img src="docs/images/ngau-nhien-light.png" alt="Phân phối 2.000 danh mục ngẫu nhiên và tỷ lệ báo nhầm theo số chiến lược đã thử" width="100%">
</picture>

Luật chặt cũng có giá: một chiến lược hơn thật 4%/năm chỉ qua được khoảng 12% số lần. Lợi thế thật 2%/năm cần khoảng **19 năm** dữ liệu mới phát hiện được với độ chắc 80%.

</details>

<details>
<summary><b>🤖 Máy học: đã thử gì</b></summary>

<br>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/may-hoc-dark.png">
<img src="docs/images/may-hoc-light.png" alt="10.000 USD khi có và không có LightGBM" width="100%">
</picture>

Mô hình học lại mỗi năm, chỉ dùng dữ liệu đã có lúc đó. Độ khớp dự báo (IC) ở đoạn kiểm 2018-2024 là 0,010 (t = 0,9), gần bằng 0. Cài sẵn tín hiệu giả vào dữ liệu thì chính các mô hình này tìm ra, nên quy trình chạy đúng; nhưng lợi thế thật rất nhỏ vẫn có thể bị bỏ sót.

</details>

---

## 🛡️ Rủi ro

| Thước đo | Giá trị | Ghi chú |
|---|:-:|---|
| 💥 **Giữ qua 2007-2009** | **-53%** | Theo tỷ trọng hôm nay; công ty chưa niêm yết cho đi theo S&P 500 |
| 🎲 **Khả năng lỗ sau 12 tháng** | 33-43% | Tùy lãi trung bình giả định là 10% hay 4%/năm |
| 🎯 **Độ tập trung** | 42% ở 5 mã | Nhóm công nghệ chiếm 44% danh mục |
| 📈 **Dao động dự báo** | 26%/năm | S&P 500: 20% |

> ⚠️ Xác suất 12 tháng **không lường được đợt sập như 2008**. Muốn biết mình chịu nổi không thì nhìn mức -53%.

---

## 🧩 Gộp hàng trăm tín hiệu yếu

Làm theo cách các quỹ lớn công bố: nhiều tín hiệu yếu, mô hình rủi ro nhân tố, bộ tối ưu có trừ phí, và bản mua/bán khống trung hòa thị trường để đo riêng tài chọn mã. Luật chốt trước khi chạy; 2013-2017 để chọn, 2018-2024 để kiểm.

| 2018-2024, sau phí | Kết quả | Kết luận |
|---|:-:|---|
| Mua/bán khống trung hòa | Sharpe **0,17** (khoảng 95%: -0,59 tới 0,91) | Chưa chứng minh được |
| Chỉ mua, nghiêng quanh 50 công ty lớn | 15,2% một năm, bản gốc 16,4% | Kém hơn |

**Kết luận:** chưa có bằng chứng là có tài chọn mã, nên danh mục 50 công ty lớn giữ nguyên, hai bản này chỉ chạy giả lập. Mô hình rủi ro còn cho thấy phần hơn của danh mục 50 công ty so với cả rổ S&P 500 ở giai đoạn này chủ yếu nhờ công ty rất lớn tăng tốt (+1,8% một năm), không phải nhờ chọn mã (+0,3%).

> Đoạn kiểm đã mở **hai lần**. Lượt đầu bị lộ các lần tách cổ phiếu về sau qua giá điều chỉnh; sửa xong thì Sharpe mua/bán khống giảm từ 0,34 xuống 0,17. Cả hai lượt đều giữ ở [`report/lab/m`](report/lab/m) và tính vào số lần thử.

---

## 🏗️ Kiến trúc

```mermaid
flowchart LR
    SRC["Dữ liệu miễn phí<br/>Yahoo, SEC EDGAR, Binance,<br/>Kenneth French, FRED"] --> GATE

    subgraph CORE["Quy trình nghiên cứu (Python)"]
        GATE["Cổng chất lượng dữ liệu"] --> FEAT["Đặc trưng đúng thời điểm"]
        FEAT --> MODEL["Tín hiệu và mô hình"]
        MODEL --> PORT["Xây danh mục"]
        PORT --> ENGINE["Engine backtest<br/>phí, độ trễ, hủy niêm yết"]
        ENGINE --> STAT["Thống kê<br/>bootstrap, Holm, PBO"]
        STAT --> LOG[("experiments.csv")]
    end

    PORT --> WEB["Trang web ngoại tuyến"]
    STAT --> WEB
    PORT --> PAPER["Danh mục giả lập<br/>và cảnh báo"]

    style CORE fill:#13233b,stroke:#257de0,color:#f2f6fb
    style SRC fill:#257de0,stroke:#257de0,color:#ffffff
    style WEB fill:#00775f,stroke:#00775f,color:#ffffff
    style PAPER fill:#6a4ce2,stroke:#6a4ce2,color:#ffffff
```

**Một ý tưởng phải qua những bước nào**

1. **Ghi trước** giả thuyết, tham số và luật đạt.
2. **Tìm** trên dữ liệu tới 2017, rồi khóa ứng viên tốt nhất.
3. **Kiểm** một lần trên 2018-2024, có hiệu chỉnh vì thử nhiều bản.
4. **Cố phá**: phí gấp đôi, mua trễ, đổi tham số lân cận, bỏ bớt mã.
5. **Tính lại** các số chính bằng code riêng. Trượt ở bước nào là loại.

---

## 🚀 Bắt đầu

<details open>
<summary><b>Cài đặt trên Windows (PowerShell)</b></summary>

```powershell
git clone https://github.com/hnkk12/quant-system.git
cd quant-system
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:SEC_CONTACT_EMAIL = "<email của bạn>"   # SEC đòi người tải hồ sơ để lại email
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe run.py update
.\.venv\Scripts\python.exe run.py watchlist
```

Sau đó mở `report/phan_bo.html`. Dữ liệu và các trang đã dựng không nằm trong repo. Lần tải đầu lâu hơn các lần sau nhiều. Chép trang sang máy khác thì chép cả `report/plotly.min.js`.

`QF_DATA_DIR` đổi thư mục dữ liệu; không đặt thì dùng `data/`. `requirements.lock` ghi đúng từng phiên bản đã dùng.

</details>

<details>
<summary><b>Các lệnh</b></summary>

<br>

| `run.py ...` | Làm gì | Kết quả |
|---|---|---|
| `update` | Tải dữ liệu, dựng bảng, chạy cổng chất lượng | `data/processed/`, `data_quality.md` |
| `watchlist` | Dựng danh mục đề xuất | `report/phan_bo.html`, `report/watchlist.html` |
| `daily` | Giá mới, rủi ro, sổ giả lập, sổ chỉ ghi thêm | `report/hang_ngay.html`, `track/` |
| `report` | Dựng lại các trang bằng chứng từ kết quả đã lưu | `report/index.html`, `report/kiem_thu.html` |
| `research` | Kiểm từng tín hiệu có dự báo được không | `report/research.html` |
| `backtest` | Chạy thử công thức gốc trên quá khứ | `report/backtest.html`, `report/risk.html` |
| `models` | So mọi mô hình với mốc | `report/models.html` |
| `paper` | Ghi danh mục giả lập | `data/processed/paper/*.csv` |
| `monitor` | Báo dữ liệu cũ, giảm sâu, vượt giới hạn, mô hình trôi | In ra màn hình |

`holdout` đã dùng một lần, không chạy lại.

**Hằng ngày:** `update` → `monitor` → `paper` → `watchlist`. Nếu `update` báo cổng không đạt, đọc `data_quality.md` trước khi tin các trang.

**Mã thoát:** `0` ổn; `1` lỗi hoặc cổng dữ liệu không đạt; `2` có cảnh báo dừng hoặc gõ sai lệnh; `3` lệnh chưa làm.

</details>

<details>
<summary><b>Test</b></summary>

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

319 test kiểm engine, phí, chống nhìn trộm tương lai, thống kê, mô hình, mô hình rủi ro, bộ tối ưu, sổ thành tích, dữ liệu và trang web.

</details>

<details>
<summary><b>Cấu trúc thư mục</b></summary>

```
run.py            # điểm chạy lệnh
config/           # cấu hình dữ liệu, phí, rủi ro, chiến lược
data/             # tải dữ liệu, bảng đúng thời điểm, cổng chất lượng
features/         # đặc trưng giá, tài chính, sự kiện
alpha/            # tín hiệu và mô hình: Ridge, LightGBM, Kalman, nhân tố
portfolio/        # quy tắc 50 công ty, HAR, tối ưu danh mục
risk/             # hiệp phương sai, độ phơi nhiễm, giới hạn, stress test
engine/           # engine backtest, phí, futures
evaluation/       # thước đo, bootstrap, phân rã, thử phương pháp
lab/              # lịch sử dài, biến động, máy học, kiểm thử
systematic/       # mô hình rủi ro, 276 tín hiệu, bộ tối ưu, sổ giả lập
monitor/          # danh mục giả lập, trôi mô hình, cảnh báo
report/           # các trang web và kết quả đã lưu
tests/            # bộ test pytest
```

</details>

---

## 🚧 Giới hạn đã biết

- **Thiên lệch sống sót:** nhiều mã đã rời S&P 500 không có giá miễn phí: 32% số thành viên đầu 2011, 4% đầu 2024. Vì vậy backtest có thể đẹp hơn thực tế.
- Giá cổ phiếu **chỉ có một nguồn** (Yahoo); ngành lấy theo phân loại gần nhất.
- **Chưa tính thuế.** Phí và trượt giá có chỗ là giả định, ghi trong [`config/costs.yaml`](config/costs.yaml).
- Số cổ phiếu của công ty nhiều hạng (V, BRK-B...) được quy về hạng có giá, có sai số nhỏ.
- **Chưa có thành tích thật** và không nối với sàn nào. Sổ giả lập mới bắt đầu, chỉ lưu trên máy.
- Phí vay bán khống giả định 0,5% một năm; mã khó vay đắt hơn nhiều.
- Giai đoạn 2011-2024 rất tốt cho công ty lớn, và quy tắc danh mục được chốt khi đã biết điều đó.

Đọc thêm: [`DECISIONS.md`](DECISIONS.md) ghi quyết định và lý do, [`docs/nghien_cuu`](docs/nghien_cuu) ghi luật của từng phép thử, [`data_quality.md`](data_quality.md) ghi dữ liệu thiếu gì.

---

## ⚠️ Lưu ý

Dự án chỉ phục vụ nghiên cứu và học tập, **không phải tư vấn đầu tư**. Cổ phiếu và crypto có thể mất phần lớn giá trị. Kết quả quá khứ hoặc giả lập không bảo đảm cho tương lai.

---

<div align="center">

### 👤 Tác giả

**Hà Nam Khang**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-hnkk12-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hnkk12/)
[![GitHub](https://img.shields.io/badge/GitHub-hnkk12-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hnkk12)
[![HKFin AI](https://img.shields.io/badge/HKFin%20AI-hkfinai.com-E0A92E?style=for-the-badge)](https://hkfinai.com)

<sub>© 2026 Hà Nam Khang. Giữ mọi quyền.</sub>

</div>
