"""DỮ LIỆU GIẢ sinh bằng code, chỉ để test. Không bao giờ ghi vào data/."""
import numpy as np
import pandas as pd

from data.schema import FUNDAMENTAL_FIELDS, FUNDAMENTAL_STOCK

STOCKS = ["FAKEA", "FAKEB", "FAKEC", "FAKED"]
COINS = ["BTCUSDT", "FAKE1USDT", "FAKE2USDT"]


def _prices(rng, symbols, dates):
    frames = []
    for s in symbols:
        n = len(dates)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n)))
        open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.005, n))
        frames.append(pd.DataFrame({
            "date": dates, "symbol": s, "open": open_,
            "high": np.maximum(open_, close) * 1.01, "low": np.minimum(open_, close) * 0.99,
            "close": close, "adj_close": close, "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
        }))
    return pd.concat(frames, ignore_index=True)


def make_sample(seed=0, start="2022-01-01", end="2025-06-30"):
    """dict tên bảng -> DataFrame; kéo qua mốc holdout để test việc cắt."""
    rng = np.random.default_rng(seed)
    bdays, days = pd.bdate_range(start, end), pd.date_range(start, end)

    rows = []
    for s in STOCKS:
        for q in pd.date_range(start, end, freq="QE"):
            for f in FUNDAMENTAL_FIELDS:
                value = 1e8 if f == "shares_outstanding" else rng.uniform(5e8, 1e9) * (3 if f in FUNDAMENTAL_STOCK else 1)
                rows.append((s, q, q + pd.Timedelta(days=40), f, value))
    fundamentals = pd.DataFrame(rows, columns=["symbol", "period_end", "filed", "field", "value"])

    membership = pd.DataFrame({
        "symbol": STOCKS,
        "start_date": pd.to_datetime([start] * 4),
        "end_date": pd.to_datetime([None, None, None, "2023-07-03"]),
        "sector": ["Tech", "Tech", "Health", "Energy"],
    })
    funding_time = pd.date_range(start, end, freq="8h")
    funding = pd.concat([pd.DataFrame({
        "time": funding_time, "date": funding_time.normalize(), "symbol": s,
        "funding_rate": rng.normal(0.0001, 0.0002, len(funding_time))}) for s in COINS], ignore_index=True)
    factors = pd.DataFrame({"date": bdays, **{c: rng.normal(0, 0.005, len(bdays))
                                              for c in ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]}, "rf": 0.0001})
    return {
        "stocks_prices": _prices(rng, STOCKS, bdays),
        "stocks_benchmark": _prices(rng, ["^SP500TR"], bdays),
        "fundamentals": fundamentals,
        "membership": membership,
        "issuers": pd.DataFrame({"symbol": ["FAKEA", "FAKEB"], "cik": [1, 2], "issuer": [1, 2]}),
        "splits": pd.DataFrame({"date": pd.to_datetime(["2023-03-01"]), "symbol": ["FAKEB"], "ratio": [2.0]}),
        "crypto_spot": _prices(rng, COINS, days),
        "crypto_futures": _prices(rng, COINS, days),
        "funding": funding,
        "stock_perps": _prices(rng, ["FAKEAUSDT"], days),
        "stock_perps_funding": funding[funding["symbol"] == "BTCUSDT"].assign(symbol="FAKEAUSDT"),
        "factors": factors,
    }
