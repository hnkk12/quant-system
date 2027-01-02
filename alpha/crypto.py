"""PLAN 6.3: chỉ coin trên trung bình 200 ngày, xếp theo lợi nhuận 6 tháng. Không ML."""
COLUMNS = ["signal_date", "symbol", "score", "mom_6", "ma_ratio"]


def score(features, momentum_column="mom_6"):
    """features (chỉ coin trong vũ trụ): date, symbol, mom_6, above_ma200, ma_ratio."""
    ok = features[features["above_ma200"].astype(bool) & features[momentum_column].notna()]
    out = ok.rename(columns={"date": "signal_date"}).assign(score=ok[momentum_column].astype(float))
    return out[COLUMNS].sort_values(["signal_date", "symbol"]).reset_index(drop=True)
