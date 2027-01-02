from dataclasses import dataclass

import pandas as pd

CASH = "CASH"
WEIGHT_COLUMNS = ["signal_date", "symbol", "weight"]
EQUITY_COLUMNS = ["date", "equity", "cash", "ret", "gross_exposure"]
TRADE_COLUMNS = ["signal_date", "date", "symbol", "side", "qty", "price", "notional", "cost", "status"]
COST_COLUMNS = ["date", "symbol", "commission", "tax", "spread", "impact", "funding"]
POSITION_COLUMNS = ["date", "symbol", "qty", "price", "value", "weight"]


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    trades: pd.DataFrame
    costs: pd.DataFrame
    positions: pd.DataFrame
