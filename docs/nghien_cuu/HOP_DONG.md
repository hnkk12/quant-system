# Hợp đồng giữa các phần

Code thật: `data/schema.py` (bảng), `data/io.py` (đọc/ghi), `engine/types.py` (engine), `config/*.yaml`.

## Chung
- Gốc dữ liệu: `QF_DATA_DIR`, mặc định `<repo>/data`. Cache: `data.config.cache_dir()`. Config: `data.config.load_config("data"|"strategy"|"risk"|"costs")`.
- Ngày: `datetime64` không múi giờ, 00:00. Crypto: ngày của nến UTC. Mã: stocks kiểu yfinance (`BRK-B`), crypto `BTCUSDT`.
- **Holdout:** ngày `>= 2024-12-24`. Mọi hàm đọc mặc định cắt bỏ; `include_holdout=True` chỉ khi có lý do ghi rõ (ngoại lệ: tải dữ liệu, cổng chất lượng).
- Test dùng fixture `sample` / `sample_dir` (`tests/sample.py`, dữ liệu GIẢ). Chạy: `python -m pytest`.

## Bảng Parquet (`<QF_DATA_DIR>/processed/`)
Cột đúng thứ tự dưới đây. **PRICE** = `date, symbol, open, high, low, close, adj_close, volume`.

| tên bảng | đường dẫn | cột | khóa |
|---|---|---|---|
| stocks_prices | stocks/prices.parquet | PRICE | date, symbol |
| stocks_benchmark | stocks/benchmark.parquet | PRICE (`^SP500TR`) | date, symbol |
| fundamentals | stocks/fundamentals.parquet | symbol, period_end, filed, field, value | symbol, period_end, field |
| membership | stocks/membership.parquet | symbol, start_date, end_date, sector | symbol, start_date |
| splits | stocks/splits.parquet | date, symbol, ratio | date, symbol |
| crypto_spot | crypto/spot.parquet | PRICE (adj_close = close) | date, symbol |
| crypto_futures | crypto/futures.parquet | PRICE | date, symbol |
| funding | crypto/funding.parquet | time, date, symbol, funding_rate | time, symbol |
| factors | reference/factors.parquet | date, mkt_rf, smb, hml, rmw, cma, mom, rf (số thập phân/ngày) | date |

- **Giá stocks:** `open/high/low/close/volume` đã điều chỉnh chia tách, chưa điều chỉnh cổ tức; `adj_close` điều chỉnh cả hai. Giá tổng lợi nhuận: `x * adj_close / close`. Thiếu giá thì không có dòng.
- **Crypto:** `volume` theo coin; giá trị giao dịch = `close * volume`.
- **membership:** `start_date <= d < end_date`; `end_date` NaT = còn trong chỉ số. `sector` GICS.
- **splits:** `ratio` = 2.0 nghĩa là 1 thành 2; `date` = ngày hiệu lực. Không cắt theo holdout.
  - Giá chưa điều chỉnh tại t (lọc 5 USD): `close(t) * Π ratio(date > t)`.
  - Vốn hóa tại t: `close(t) * shares_outstanding * Π ratio(date > period_end của số cổ phiếu)`.
- **fundamentals:** field ∈ `revenue, gross_profit, operating_income, net_income, cfo, capex` (giá trị **của riêng một quý**, đã tách từ lũy kế/năm) và `equity, total_assets, shares_outstanding` (tại thời điểm). `capex` dương; FCF = cfo − capex. Chỉ giữ bản công bố đầu tiên; số quý suy ra lấy `filed` của hồ sơ muộn nhất dùng để tính. Tại ngày tín hiệu t chỉ dùng `filed < t`.

## Hàm đọc (`from data import io`)
```
io.load_prices(market, start=None, end=None, symbols=None, include_holdout=False)  # market: stocks|crypto_spot|crypto_futures
io.load_benchmark("stocks"|"crypto", ...)     io.load_fundamentals(asof=None, ...)
io.load_membership()   io.members_on(date) -> symbol, sector
io.load_splits(symbols=None)   io.load_funding(...)   io.load_factors(...)
io.write_table(df, tên_bảng)   # tự kiểm schema
```

## Giữa đặc trưng, alpha, danh mục
- Đặc trưng: `date, symbol, <tên đặc trưng>...`, chỉ dùng thông tin có tại `date`.
- Điểm (alpha): `signal_date, symbol, score, <điểm thành phần>...`; điểm cao = tốt; chỉ mã trong vũ trụ tại ngày đó.
- Ngày tín hiệu: stocks = phiên cuối quý; crypto = ngày cuối tháng.

## Engine
```
engine.backtest.run_backtest(weights, prices, costs, initial_capital=10000, market="stocks", funding=None) -> BacktestResult
```
(`run_backtest` chưa viết; `BacktestResult` đã có ở `engine/types.py`.)

**Vào**
- `weights`: `signal_date, symbol, weight`. Mỗi signal_date là **toàn bộ** danh mục đích: mã đang giữ mà vắng = bán hết; tổng |weight| còn thiếu so với 1 là tiền mặt; toàn tiền mặt = một dòng `symbol="CASH", weight=0`. weight âm = short (chỉ futures).
- `prices`: bảng PRICE (cả open và adj_close). `costs`: dict của `costs.yaml`, `market` chọn mục. `funding`: bảng funding (futures).
- Tính ở close ngày t, khớp ở open của phiên kế tiếp của mã đó, giá `open * adj_close / close`.

**Ra** (`BacktestResult`)

| bảng | cột | quy ước |
|---|---|---|
| equity | date, equity, cash, ret, gross_exposure | mỗi ngày một dòng, định giá theo adj_close |
| trades | signal_date, date, symbol, side, qty, price, notional, cost, status | side buy/sell; qty, notional dương; price trước chi phí; status filled/partial/rejected |
| costs | date, symbol, commission, tax, spread, impact, funding | USD; dương = trả |
| positions | date, symbol, qty, price, value, weight | cuối ngày; qty âm = short; qty lẻ, theo đơn vị đã điều chỉnh |

Mã hết dữ liệu giá khi đang giữ (hủy niêm yết): thanh lý ở adj_close cuối cùng và ghi giả định.

Lưu kết quả: `<QF_DATA_DIR>/processed/results/<run_id>/{equity,trades,costs,positions}.parquet`.

## CLI
`run.py`: lệnh mới đăng ký vào `HANDLERS` (hàm nhận `args`, trả mã thoát). Lệnh chưa làm thoát mã 3.

## Rủi ro và xây danh mục (đợt C)
```
portfolio.construct.build_weights(scores, prices, market, method, sectors=None, benchmark=None, holdings=(),
                                  signal_dates=None, config=None) -> (weights, log)
```
- `method`: equal | inverse_vol | optimize. `market`: stocks | crypto_spot. `scores`: `signal_date, symbol, score` (NaN bị bỏ).
- `sectors` ({mã: ngành}) và `benchmark` (bảng PRICE) bắt buộc với stocks. Một `sectors` dùng cho mọi ngày.
- **Crypto: `scores` phải chỉ gồm coin đã qua lọc xu hướng** (trên trung bình 200 ngày); hàm không tự lọc.
- `signal_dates`: thêm ngày tín hiệu không có mã đủ điều kiện để ra dòng `CASH`.
- `log`: `signal_date, level (info|warning|violation), message`. `violation` = giới hạn không đạt được.
- Hàm con: `risk.covariance.daily_returns / covariance`, `risk.exposures.betas / exposures / sector_weights`, `risk.limits.check_limits(weights, market, config['risk']['limits'], sectors, beta, vol_annual)`, `risk.stress.portfolio_returns / var_cvar / period_stress / shock`.
- `exposures(..., features=)` nhận bảng đặc trưng `date, symbol, <tên>...` (vốn hóa, đà tăng, giá trị).

## Engine, thay đổi đợt C
- `costs.yaml`: `stocks.buy_with_unsettled` (mặc định true: mua bán cùng khớp open t+1; false: chờ tiền về T+1), `delist_haircut` (mặc định 0).
- `status=filled` nếu lệnh mua đạt ít nhất 99% số tiền định mua và không chạm trần ADV.
- `equity.cash` gồm cả tiền bán chờ thanh toán.

## Đợt E: chỗ cắm cho đợt F0 và các phần sau
- `report.pipeline.evaluate(market, weights, prices, capital=None, scenarios=None)` → `{kịch bản: BacktestResult}`; một phương án mới chỉ cần tạo `weights`. Mã nhiều thị trường trong một danh mục (P1, P2) chưa hỗ trợ: lịch và phí đang theo một thị trường.
- `report.pipeline.cached_features(market)` → `scores, log, sectors, universe, features` (lưu theo hash dữ liệu, config, code). Thêm thư mục code mới ảnh hưởng đặc trưng thì thêm vào `cache_key`.
- Mỗi lần thử ghi bằng `evaluation.statistics.log_trials("experiments.csv", [...])` (cột `stage, market, name, config, sharpe, cagr, max_drawdown, time`); Deflated Sharpe đếm theo dòng của thị trường.
- `evaluation.statistics`: `bootstrap_sharpe`, `deflated_sharpe`, `pbo(DataFrame lợi suất ngày theo phương án)`.
- `run_backtest(..., market="crypto_futures", funding=, leverage=)`; `status` thêm `liquidated`; `equity.cash` của futures gồm cả ký quỹ.
- Song song: `report.pipeline.pmap`, tối đa 3 tiến trình.

## Bổ sung đợt B
- **Stock perpetual:** bảng RIÊNG `stock_perps` (cột PRICE, `crypto/stock_perps.parquet`) và `stock_perps_funding` (cột như funding); đọc bằng `io.load_prices("stock_perps", include_holdout=True)`, `io.read_table("stock_perps_funding", include_holdout=True)`. Ánh xạ `crypto/stock_perps.csv` (`symbol, stock, first_date`). `crypto_futures`/`funding` không chứa cổ phiếu. Lịch sử từ 2026 nên toàn bộ trong holdout. Giao dịch cả cuối tuần: so giá theo ngày có giá cổ phiếu.
- **reviewed.csv / cổng:** xem `data/quality.py`; kết quả ở `data_quality.md`.

## Bổ sung G1
- Bảng `issuers` (`stocks/issuers.parquet`): `symbol, cik, issuer`; đọc bằng `io.load_issuers()`. Mã cùng `issuer` là các hạng cổ phiếu của một công ty (hiện: GOOG/GOOGL, FOX/FOXA, NWS/NWSA, UA/UAA). Dùng cho G1-03.
- `fundamentals.shares_outstanding` của V, BRK-B, STZ, HSY, TSN... đã quy về hạng có giá (cấu hình `shares_by_class` trong `config/data.yaml`).
- Cổng mới: "thiếu vốn hóa" (reviewed gate `no_cap`), "mất mã" (gate `lost`: `update` giữ bảng cũ).
