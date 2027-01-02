import pandas as pd

r = pd.read_csv("report/methods_N7_curves.csv", index_col=0, parse_dates=True)[["c", "sp500"]]
r.columns = ["50 công ty lớn", "S&P 500"]          # mỗi ô là lãi của một phiên

years = len(r) / 252                               # một năm khoảng 252 phiên
wealth = (1 + r).cumprod()                         # 1 USD thành bao nhiêu
cagr = wealth.iloc[-1] ** (1 / years) - 1
vol = r.std() * 252 ** 0.5
drawdown = (wealth / wealth.cummax() - 1).min()

print(pd.DataFrame({"lãi/năm": cagr, "dao động": vol, "giảm sâu": drawdown}).round(3))
