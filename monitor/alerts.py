"""Cảnh báo. `stop` = True thì watchlist và paper không xuất danh mục mới."""
from dataclasses import dataclass

import pandas as pd
from pandas.tseries.holiday import (AbstractHolidayCalendar, GoodFriday, Holiday, USLaborDay, USMartinLutherKingJr,
                                    USMemorialDay, USPresidentsDay, USThanksgivingDay, nearest_workday,
                                    sunday_to_monday)

from data.config import load_config
from evaluation.metrics import drawdown
from features.price import wide
from risk.covariance import daily_returns
from risk.exposures import betas
from risk.limits import check_limits


class NYSE(AbstractHolidayCalendar):
    """Ngày nghỉ thường lệ của sàn (không gồm ngày đóng cửa đột xuất)."""
    rules = [Holiday("New Year", month=1, day=1, observance=sunday_to_monday), USMartinLutherKingJr, USPresidentsDay,
             GoodFriday, USMemorialDay,
             Holiday("Juneteenth", month=6, day=19, start_date="2022-01-01", observance=nearest_workday),
             Holiday("Independence Day", month=7, day=4, observance=nearest_workday), USLaborDay, USThanksgivingDay,
             Holiday("Christmas", month=12, day=25, observance=nearest_workday)]


@dataclass
class Alert:
    market: str
    kind: str
    message: str
    stop: bool


def missed_periods(market, last, today):
    """Số phiên (stocks) hoặc ngày (crypto) đã xong mà dữ liệu chưa có; hôm nay chưa đóng nên không tính."""
    start, end = pd.Timestamp(last) + pd.Timedelta(days=1), pd.Timestamp(today) - pd.Timedelta(days=1)
    if start > end:
        return 0
    if market == "crypto":
        return (end - start).days + 1
    holidays = NYSE().holidays(start, end)
    return len(pd.bdate_range(start, end).difference(holidays))


def today_utc():
    return pd.Timestamp.now("UTC").tz_localize(None).normalize()


def stale(market, last, today=None):
    limit = load_config("risk")["alerts"]["stale_data_days"]
    n = missed_periods(market, last, today or today_utc())
    if n <= limit:
        return []
    unit = "phiên giao dịch" if market == "stocks" else "ngày"
    return [Alert(market, "dữ liệu cũ", f"dữ liệu tới {pd.Timestamp(last):%d/%m/%Y}, thiếu {n} {unit} "
                                        f"(ngưỡng {limit}); chạy `run.py update`", True)]


def drawdown_alert(market, equity):
    """equity: Series vốn giả lập (paper)."""
    limit = load_config("risk")["alerts"]["max_drawdown"][market]
    if equity is None or len(equity) < 2:
        return []
    now = float(-drawdown(equity).iloc[-1])
    if now <= limit:
        return []
    return [Alert(market, "giảm sâu", f"danh mục giả lập đang giảm {now:.0%} từ đỉnh (ngưỡng {limit:.0%})", True)]


def limit_violations(market, weights, data, sectors, date):
    """Giới hạn mục 7 cho danh mục chọn từng mã."""
    risk = load_config("risk")
    beta = None
    if market == "stocks" and weights:
        window = risk["covariance"]["window_days"]["stocks"]
        prices = data["prices"][data["prices"]["symbol"].isin(list(weights))]
        bench = data["benchmark"].set_index("date")["adj_close"].sort_index().pct_change()
        beta = betas(daily_returns(prices), bench, date, list(weights), window,
                     int(window * risk["covariance"]["min_obs_fraction"]))
        beta = beta.reindex(list(weights)).fillna(1.0)
    name = "stocks" if market == "stocks" else "crypto_spot"
    found = check_limits(weights, name, risk["limits"], sectors, beta, tol=1e-5)
    return [Alert(market, "vi phạm giới hạn", str(v), True) for v in found]
