<div align="center">

**English** | [Tiếng Việt](README.vi.md)

<img src="docs/banner.svg" alt="Quant System: evidence-first equity research" width="100%">

# Quant System: Evidence-First Equity Research

**A local research platform that turns free market data into a concrete S&P 500 stock portfolio, then tries hard to prove itself wrong.**

*Designed and developed by **[Ha Nam Khang](https://www.linkedin.com/in/hnkk12/)***

<br>

<img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.12">
<img src="https://img.shields.io/badge/pandas-3.1-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/scikit--learn-1.10-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/LightGBM-4.7-02569B?style=for-the-badge" alt="LightGBM">
<img src="https://img.shields.io/badge/Plotly-7.2-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly">

<img src="https://img.shields.io/badge/Markets-S%26P%20500%20%2B%20Crypto-257DE0?style=flat-square" alt="Markets">
<img src="https://img.shields.io/badge/Rebalance-Quarterly-7D8592?style=flat-square" alt="Rebalance">
<img src="https://img.shields.io/badge/Configurations%20tested-465-6A4CE2?style=flat-square" alt="Configurations tested">
<img src="https://img.shields.io/badge/Tests-319%20passing-2EA043?style=flat-square&logo=pytest&logoColor=white" alt="Tests">
<img src="https://img.shields.io/badge/Data-100%25%20free%20sources-12AF9F?style=flat-square" alt="Data">
<img src="https://img.shields.io/badge/Status-Research%20only%2C%20no%20live%20orders-EC3333?style=flat-square" alt="Status">

<br>

[Highlights](#-highlights) ·
[Portfolio](#-the-portfolio) ·
[Results](#-results) ·
[Stress-testing the idea](#-stress-testing-the-idea) ·
[Risk](#%EF%B8%8F-risk) ·
[Architecture](#%EF%B8%8F-architecture) ·
[Quick Start](#-quick-start) ·
[Limitations](#-known-limitations)

</div>

---

> **The honest headline:** 465 configurations were tested and **none was proven to beat simply holding the index**. The system therefore recommends the 50 largest US companies and labels them *"on par with the S&P 500"*, not better.

## ✨ Highlights

<table>
<tr>
<td width="50%" valign="top">

### 🔬 Research discipline
- Rules and candidates are **written down before** results are seen
- **24-month holdout opened exactly once**, never reused
- Every candidate is logged in [`experiments.csv`](experiments.csv)
- Automated **look-ahead tests** that catch deliberately cheating engines

</td>
<td width="50%" valign="top">

### 🧮 Models and statistics
- Ridge, LightGBM, ElasticNet, GARCH, HAR, Kalman, Markov regimes, HRP, CVaR
- **276 published weak signals** combined five ways, behaving like only about 9 independent ones
- Block-bootstrap Sharpe intervals, Holm correction, Deflated Sharpe, PBO, SPA
- **Synthetic markets** measure how often the process fools itself

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🛡️ Risk
- **Barra-style factor risk model** splits profit and risk into market, sector, style and stock picking
- Cost-aware optimiser with sector, beta and position limits
- HAR volatility forecast per stock and for the whole portfolio
- Risk contribution by stock, beta, VaR and historical crash replays
- 12-month outcome range with its assumption shown next to it

</td>
<td width="50%" valign="top">

### 🖥️ Dashboard
- Offline HTML pages: open with a double-click, **no server**
- Portfolio map, per-stock charts, light and dark mode, phone layout
- Daily page with three paper books and a **hash-chained ledger** that detects edits to past rows
- Every conclusion links to the evidence behind it

</td>
</tr>
</table>

---

## 🎯 The Portfolio

| Rule | Value |
|---|---|
| **Universe** | S&P 500 members on that date |
| **Selection** | 50 largest companies by market cap, one share class per company |
| **Weights** | Proportional to market cap, **10% cap** per stock |
| **Rebalance** | Every quarter, traded the session after quarter-end |
| **Leverage** | None |

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/mua-gi-dark.png">
<img src="docs/images/mua-gi-light.png" alt="Decision page: summary tiles and a map of the 50 holdings, sized by weight and shaded by forecast volatility" width="100%">
</picture>

<sub>The dashboard is in Vietnamese. Tile size is portfolio weight, darker blue is higher forecast volatility.</sub>

---

## 📊 Results

Backtest from April 2011 to September 2024, quarterly rebalancing, 0.1% cost per trade, before tax.

| | CAGR | Volatility | Sharpe | Max drawdown |
|---|:-:|:-:|:-:|:-:|
| 🔵 **50 largest companies (in use)** | **15.0%** | 17.7% | **0.82** | -29.8% |
| ⚪ S&P 500 | 13.6% | 17.3% | 0.76 | -33.8% |
| 🟠 Growth-stock screen only | 5.9% | 16.2% | 0.36 | -32.2% |

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/backtest-dark.png">
<img src="docs/images/backtest-light.png" alt="Growth of 10,000 USD since 2011 for the 50 largest companies, the S&P 500 and the growth-stock screen" width="100%">
</picture>

> **Why "on par" and not "better"?** The 95% interval for the Sharpe difference is **-0.07 to +0.16**. It contains zero, so the gap may be luck.

<details>
<summary><b>🔒 Final exam: the 24-month holdout (opened once)</b></summary>

<br>

Results of the models that had been selected **before** the holdout was opened:

| Held-out 24 months | Total return | Benchmark |
|---|:-:|:-:|
| Stocks: Ridge + optimiser | +9.0% | S&P 500: **+26.1%** |
| Crypto: BTC + ETH with 200-day filter | **-12.7%** | BTC: -49.4% |

The stock model lost to the index, so it is not used to build the portfolio. A simple baseline formula returned +47.8% in the same window, but it had clearly lost in 2015-2024; picking it now would defeat the purpose of a holdout. The 50-company rule was adopted **after** the holdout had been opened, so it has not been scored on that period.

</details>

---

## 🧪 Stress-Testing the Idea

| Question | Test | Answer |
|---|---|---|
| Is it a real edge? | Largest-decile US stocks, 1926-2024 | ❌ **10.0%/yr vs 10.3%** for the market; lost in 67% of 10-year periods |
| Is it fragile? | 63 rebalance dates, 5× fees, 21-day delay (one at a time) | ✅ CAGR stays between 15.2% and 15.5% |
| Does it depend on a few names? | Remove the 5 biggest contributors | ⚠️ CAGR falls from 15.4% to **11.6%** |
| Can ML improve the weights? | Ridge and LightGBM on 40 features | ❌ Sharpe **+0.005**, and negative at double fees |
| Can factor tilts help? | Momentum, profitability, value, investment | ❌ Not significant; fails at double fees in 3 of 4 regions |
| Does the process fool itself? | 352 useless strategies on synthetic markets | 99.7% show an apparent winner, **1.7%** survive the rules |

<sub>Robustness rows use an independent rebuild over January 2011 to December 2024, so the base CAGR is 15.4% instead of 15.0%.</sub>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/lich-su-dark.png">
<img src="docs/images/lich-su-light.png" alt="Relative wealth of the largest US companies against the whole market since 1926" width="100%">
</picture>

<sub>Largest US companies relative to the whole market since 1926. Rising means they win. The recent good stretch is not the rule.</sub>

<details>
<summary><b>🎲 Luck: 2,000 random portfolios and the false-discovery machine</b></summary>

<br>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/ngau-nhien-dark.png">
<img src="docs/images/ngau-nhien-light.png" alt="Distribution of 2,000 random portfolios and false discovery rate by number of strategies tried" width="100%">
</picture>

The strict rules have a price: a strategy that is truly 4% a year better would pass only about 12% of the time. A true 2% a year edge needs roughly **19 years** of data to be detected with 80% power.

</details>

<details>
<summary><b>🤖 Machine learning: what was tried</b></summary>

<br>

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/images/may-hoc-dark.png">
<img src="docs/images/may-hoc-light.png" alt="Growth of 10,000 USD with and without the LightGBM tilt" width="100%">
</picture>

Models are retrained every year on data available at that time. The information coefficient in the 2018-2024 check window is 0.010 (t = 0.9), close to zero. The same models do recover a signal planted in the data, so the pipeline works; a very small real edge could still be missed.

</details>

---

## 🛡️ Risk

| Measure | Value | Note |
|---|:-:|---|
| 💥 **2007-2009 replay** | **-53%** | Today's weights; companies not yet listed follow the S&P 500 |
| 🎲 **Chance of loss after 12 months** | 33-43% | Depends on the assumed average return (10% or 4% a year) |
| 🎯 **Concentration** | 42% in 5 stocks | Technology is 44% of the portfolio |
| 📈 **Forecast volatility** | 26% a year | S&P 500: 20% |

> ⚠️ The 12-month probabilities **cannot foresee a crash like 2008**. Use the -53% replay to judge how much loss you could live with.

---

## 🧩 Combining Hundreds of Weak Signals

The method large quant funds describe in public: many weak signals, a factor risk model, a cost-aware optimiser, and a market-neutral long-short book that isolates stock-picking skill. Rules were fixed before running; 2013-2017 was used to choose, 2018-2024 to check.

| 2018-2024, after costs | Result | Verdict |
|---|:-:|---|
| Long-short, market neutral | Sharpe **0.17** (95% interval -0.59 to 0.91) | Not proven |
| Long-only tilt around the 50 companies | 15.2% a year against 16.4% untilted | Worse |

**Conclusion:** no evidence of stock-picking skill yet, so the 50-company portfolio is unchanged and both books run on paper only. The risk model also shows that most of the 50-company portfolio's edge over the whole S&P 500 basket in this window came from very large companies doing well (+1.8% a year), not from picking stocks (+0.3%).

> The check window was opened **twice**. The first run leaked later stock splits through adjusted prices; fixing that lowered the long-short Sharpe from 0.34 to 0.17. Both runs are kept in [`report/lab/m`](report/lab/m) and counted as trials.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    SRC["Free data<br/>Yahoo, SEC EDGAR, Binance,<br/>Kenneth French, FRED"] --> GATE

    subgraph CORE["Research pipeline (Python)"]
        GATE["Data quality gate"] --> FEAT["Point-in-time features"]
        FEAT --> MODEL["Signals and models"]
        MODEL --> PORT["Portfolio construction"]
        PORT --> ENGINE["Backtest engine<br/>costs, delay, delisting"]
        ENGINE --> STAT["Statistics<br/>bootstrap, Holm, PBO"]
        STAT --> LOG[("experiments.csv")]
    end

    PORT --> WEB["Offline dashboard"]
    STAT --> WEB
    PORT --> PAPER["Paper portfolio<br/>and alerts"]

    style CORE fill:#13233b,stroke:#257de0,color:#f2f6fb
    style SRC fill:#257de0,stroke:#257de0,color:#ffffff
    style WEB fill:#00775f,stroke:#00775f,color:#ffffff
    style PAPER fill:#6a4ce2,stroke:#6a4ce2,color:#ffffff
```

**How an idea earns its place**

1. **Write** the hypothesis, parameters and pass rule first.
2. **Search** on data up to 2017, and lock the best candidates.
3. **Check** once on 2018-2024, with multiple-testing correction.
4. **Attack** it: double fees, late trades, neighbouring parameters, removed stocks.
5. **Rebuild** the key numbers with separate code. If any step fails, the idea is dropped.

---

## 🚀 Quick Start

<details open>
<summary><b>Setup on Windows (PowerShell)</b></summary>

```powershell
git clone https://github.com/hnkk12/quant-system.git
cd quant-system
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

$env:SEC_CONTACT_EMAIL = "<your email>"   # SEC asks for a contact when downloading filings
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe run.py update
.\.venv\Scripts\python.exe run.py watchlist
```

Then open `report/phan_bo.html`. Every page has an English version: use the switch in the menu, or open `report/en/phan_bo.html`. Market data and generated pages are not stored in the repository. The first download takes much longer than later updates.

</details>

<details>
<summary><b>Commands</b></summary>

<br>

| `run.py ...` | What it does | Output |
|---|---|---|
| `update` | Download data, build tables, run the quality gate | `data/processed/`, `data_quality.md` |
| `watchlist` | Build the recommended portfolio | `report/phan_bo.html`, `report/watchlist.html` |
| `daily` | New prices, risk, paper books, append-only ledger | `report/hang_ngay.html`, `track/` |
| `report` | Rebuild the evidence pages from saved results | `report/index.html`, `report/kiem_thu.html` |
| `research` | Test whether each signal predicts returns | `report/research.html` |
| `backtest` | Backtest the baseline formula | `report/backtest.html`, `report/risk.html` |
| `models` | Compare all model variants with benchmarks | `report/models.html` |
| `paper` | Record the simulated portfolio | `data/processed/paper/*.csv` |
| `monitor` | Alert on stale data, drawdown, limits and drift | Console |

`holdout` has already been used and must not be run again.

</details>

<details>
<summary><b>Tests</b></summary>

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

319 tests cover the engine, costs, look-ahead protection, statistics, models, the risk model, the optimiser, the ledger, data checks and the dashboard.

</details>

<details>
<summary><b>Project structure</b></summary>

```
run.py            # command-line entry point
config/           # data, cost, risk and strategy settings
data/             # downloaders, point-in-time tables, quality gate
features/         # price, fundamental and event features
alpha/            # signals and models: Ridge, LightGBM, Kalman, factors
portfolio/        # 50-company rule, HAR volatility, optimisers
risk/             # covariance, exposures, limits, stress tests
engine/           # backtest engine, costs, futures
evaluation/       # metrics, bootstrap, attribution, method trials
lab/              # long history, volatility, ML and tester experiments
systematic/       # risk model, 276 signals, optimiser, paper ledger
monitor/          # paper portfolio, drift and alerts
report/           # dashboard pages and saved results
tests/            # pytest suite
```

</details>

---

## 🚧 Known Limitations

- **Survivorship bias:** some delisted S&P 500 members have no free price history: 32% of members at the start of 2011, 4% at the start of 2024. Backtests can therefore look better than reality.
- **One price source** for stocks (Yahoo), and sectors use the latest classification.
- **Taxes are not modelled.** Fees and slippage are partly assumptions, marked in [`config/costs.yaml`](config/costs.yaml).
- **No live track record yet** and no broker connection. The paper ledger has only just started and stays on the local machine.
- Short borrowing is assumed to cost 0.5% a year; hard-to-borrow stocks cost far more.
- The 2011-2024 window was very kind to large US companies, and the portfolio rule was chosen knowing that.

More detail (in Vietnamese): [`DECISIONS.md`](DECISIONS.md) for decisions and their reasons, [`docs/nghien_cuu`](docs/nghien_cuu) for the test rules, [`data_quality.md`](data_quality.md) for data gaps.

---

## ⚠️ Disclaimer

This project is for research and educational purposes only. It is **not investment advice**. Stocks and crypto can lose a large part of their value. Past or simulated performance does not guarantee future results.

---

<div align="center">

### 👤 Author

**Ha Nam Khang**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-hnkk12-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hnkk12/)
[![GitHub](https://img.shields.io/badge/GitHub-hnkk12-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hnkk12)
[![HKFin AI](https://img.shields.io/badge/HKFin%20AI-hkfinai.com-E0A92E?style=for-the-badge)](https://hkfinai.com)

<sub>© 2026 Ha Nam Khang. All rights reserved.</sub>

</div>
