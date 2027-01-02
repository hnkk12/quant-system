"""Khung giá trực tiếp trong watchlist: trình duyệt tự nối Binance (dữ liệu công khai, không cần khóa, chỉ đọc).

Cổ phiếu: hợp đồng vĩnh cửu theo giá cổ phiếu trên Binance (không phải giá sàn Mỹ). Không có mạng thì trang vẫn mở được.
"""
import json
from html import escape

import pandas as pd

from alpha.plans import MA_DAYS
from data import io

COINS = 30  # số coin thanh khoản cao nhất trong bảng, luôn gồm BTC và ETH
SOURCES = {
    # đường /stream cũ của futures vẫn nối được nhưng không trả giá: phải qua /market/stream
    "stocks": {"ws": "wss://fstream.binance.com/market/stream?streams=",
               "rest": "https://fapi.binance.com/fapi/v1/ticker/price"},
    "crypto": {"ws": "wss://data-stream.binance.vision/stream?streams=",
               "rest": "https://data-api.binance.vision/api/v3/ticker/price"},
}


def pairs(market, prices):
    """{mã trong bảng giá: mã Binance}."""
    if market == "stocks":
        path = io.table_path("stock_perps").with_suffix(".csv")
        if not path.exists():
            return {}
        table = pd.read_csv(path, keep_default_na=False)
        return dict(zip(table["stock"], table["symbol"]))
    recent = prices[prices["date"] > prices["date"].max() - pd.Timedelta(days=30)]
    money = (recent["close"] * recent["volume"]).groupby(recent["symbol"]).sum().sort_values(ascending=False)
    names = list(dict.fromkeys(["BTCUSDT", "ETHUSDT", *money.index]))[:COINS]
    return {s: s for s in names}


def levels(prices, names, year=252):
    """Mỗi mã: đóng cửa cuối, đỉnh 6 tháng, trung bình 200 ngày (giá đã chỉnh split, chưa cộng cổ tức)."""
    rows, last = [], prices["date"].max()
    for s, g in prices[prices["symbol"].isin(names)].sort_values("date").groupby("symbol"):
        if g["date"].iloc[-1] < last - pd.Timedelta(days=7):
            continue  # mã đã ngừng giao dịch
        close = g.set_index("date")["close"]
        rows.append({"symbol": s, "date": close.index[-1], "close": close.iloc[-1],
                     "high": close[close.index > last - pd.DateOffset(months=6)].max(),
                     "ma": close.tail(MA_DAYS).mean() if len(close) >= MA_DAYS else float("nan"),
                     "vol": close.tail(year + 1).pct_change().std() * year ** 0.5 if len(close) >= 200 else float("nan")})
    return pd.DataFrame(rows)


def html(market, prices, first=(), weights=None):
    """Khung giá trực tiếp; `first`: mã xếp lên đầu; `weights`: tỷ trọng ở trang Mua gì, có thì thêm một cột."""
    names = pairs(market, prices)
    table = levels(prices, names, 252 if market == "stocks" else 365)
    if table.empty:
        return ""
    order = {s: i for i, s in enumerate(first)}
    table["o"] = table["symbol"].map(lambda s: order.get(s, len(order)))
    table = table.sort_values(["o", "symbol"] if market == "stocks" else ["o"], kind="stable")
    if market == "crypto":
        table = table.set_index("symbol").loc[[s for s in names if s in set(table["symbol"])]].reset_index()
    day = table["date"].max()
    num = lambda v: "" if pd.isna(v) else repr(float(v))
    share = lambda s: "" if weights is None else f"<td>{weights[s]:.2%}</td>" if s in weights else "<td>không</td>"
    body = "".join(
        f"<tr data-s='{escape(r.symbol)}' data-b='{escape(names[r.symbol])}' data-close='{num(r.close)}' "
        f"data-high='{num(r.high)}' data-ma='{num(r.ma)}'><td><b>{escape(r.symbol)}</b></td><td class='px'>…</td>"
        f"<td class='ref' data-n='{num(r.close)}'></td><td class='chg'>–</td><td class='hi'>–</td><td class='ma'>–</td>"
        f"<td>{'—' if pd.isna(r.vol) else f'{r.vol:.0%}'}</td>{share(r.symbol)}</tr>" for r in table.itertuples())
    missing = [s for s in first if s not in set(table["symbol"])]
    notes = {"stocks": "Giá từ hợp đồng theo giá cổ phiếu trên Binance, không phải giá sàn Mỹ: thường sát, nhưng ngoài "
                       "giờ sàn Mỹ mở cửa có thể lệch.",
             "crypto": "Giá spot Binance. Quy tắc trung bình 200 ngày của hệ thống chỉ xét mỗi tuần một lần, theo giá "
                       "đóng cửa."}[market]
    if missing:
        notes += f" Không có trên Binance: {escape(', '.join(missing))}."
    return (f"<div class='live' data-ws='{SOURCES[market]['ws']}' data-rest='{SOURCES[market]['rest']}'>"
            "<h3>Giá trực tiếp</h3><p><span class='state' role='status'>Cần mạng để hiện giá.</span></p>"
            f"<p class='note'>{notes} Giá này để đối chiếu, không phải tín hiệu mua bán; các cột khác "
            f"vẫn tính tới ngày dữ liệu.</p><label>Tìm mã <input class='l-text' type='search' size='8'></label>"
            "<div class='wide livebox'><table class='small'><thead><tr><th>Mã</th><th>Giá lúc này</th>"
            f"<th>Đóng cửa {day:%d/%m}</th><th>Đổi so đóng cửa</th><th>Cách đỉnh 6 tháng</th>"
            f"<th>Cách TB 200 ngày</th><th>Biến động năm qua</th>{'<th>Tỷ trọng</th>' if weights is not None else ''}</tr></thead><tbody>{body}</tbody></table></div></div>")


CSS = """.livebox{max-height:420px;overflow:auto;margin-top:6px;border:1px solid var(--line)}.livebox thead th{position:sticky;
top:0;cursor:default}.live td{font-variant-numeric:tabular-nums}.up{color:var(--good)}.down{color:var(--bad)}
.state{border-radius:12px;padding:2px 10px;background:var(--panel)}.state.on{background:var(--good-soft);color:var(--good)}
.lp{display:block;font-size:12px;white-space:nowrap}"""

JS = """
for (const box of document.querySelectorAll('.live')) {
  const rows = new Map([...box.querySelectorAll('tbody tr')].map(r => [r.dataset.b, r]));
  const state = box.querySelector('.state'), main = new Map();
  for (const c of box.closest('section').querySelectorAll('table:not(.small) td[data-k=symbol]')) main.set(c.dataset.v, c);
  const price = v => v.toLocaleString('vi-VN', v >= 1000 ? {maximumFractionDigits: 0} :
    v >= 1 ? {minimumFractionDigits: 2, maximumFractionDigits: 2} : {maximumSignificantDigits: 4});
  const pct = x => { const v = Math.abs(x) < 5e-4 ? 0 : x; return (v > 0 ? '+' : '') + (v * 100).toLocaleString('vi-VN', {minimumFractionDigits: 1,
    maximumFractionDigits: 1}) + '%'; };
  const put = (cell, v) => { cell.textContent = pct(v); cell.className = cell.className.split(' ')[0] +
    (v > 0 ? ' up' : v < 0 ? ' down' : ''); };
  for (const c of box.querySelectorAll('.ref')) c.textContent = price(+c.dataset.n);
  let seen = 0, wait = 2000;
  const tell = (text, on) => { state.textContent = text; state.classList.toggle('on', !!on); };
  const update = (name, raw) => {
    const r = rows.get(name), p = +raw;
    if (!r || !(p > 0)) return;
    const d = r.dataset;
    r.querySelector('.px').textContent = price(p);
    put(r.querySelector('.chg'), p / d.close - 1);
    put(r.querySelector('.hi'), p / d.high - 1);
    if (d.ma) put(r.querySelector('.ma'), p / d.ma - 1);
    const cell = main.get(d.s);
    if (cell) {
      let e = cell.querySelector('.lp');
      if (!e) { e = document.createElement('span'); cell.append(e); }
      e.className = 'lp'; e.textContent = price(p) + ' (' + pct(p / d.close - 1) + ')';
    }
    seen = Date.now();
  };
  const snapshot = () => fetch(box.dataset.rest).then(x => x.json())
    .then(all => { for (const x of all) update(x.symbol, x.price); }).catch(() => {});
  const connect = () => {
    const ws = new WebSocket(box.dataset.ws + [...rows.keys()].map(s => s.toLowerCase() + '@miniTicker').join('/'));
    ws.onmessage = e => { const x = JSON.parse(e.data).data; if (x) { wait = 2000; update(x.s, x.c); } };
    ws.onclose = () => { setTimeout(() => { snapshot(); connect(); }, wait); wait = Math.min(wait * 2, 60000); };
  };
  setInterval(() => {
    if (!seen) return tell('Đang kết nối, chưa có giá. Kiểm tra mạng nếu chờ lâu.');
    const at = new Date(seen).toLocaleTimeString('vi-VN');
    if (Date.now() - seen < 30000) tell('Đang chạy trực tiếp, giá lúc ' + at, true);
    else tell('Mất kết nối, giá cũ từ ' + at + '. Đang thử lại.');
  }, 1000);
  box.querySelector('.l-text').oninput = e => {
    const t = e.target.value.trim().toUpperCase();
    for (const r of rows.values()) r.hidden = !r.dataset.s.includes(t);
  };
  snapshot();
  connect();
}
"""
