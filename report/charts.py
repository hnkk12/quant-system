"""Biểu đồ dùng chung: bản đồ ô (HTML), đường, cột, phân phối (plotly). Chữ và nền theo chủ đề sáng/tối của style.py."""
from html import escape

import pandas as pd
import plotly.graph_objects as go

BLUE, ORANGE, GREEN, VIOLET, GRAY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#888888"

CSS = """.map{position:relative;width:100%;aspect-ratio:2.1;margin:8px 0}.map div{position:absolute;padding:1px;container-type:size}
.map a{display:flex;flex-direction:column;justify-content:center;align-items:center;height:100%;overflow:hidden;border-radius:3px;color:var(--ink);
text-decoration:none;font-size:13px;line-height:1.25;background:color-mix(in srgb,var(--accent) var(--v),var(--panel))}.map a b{font-size:15px}
.map a:hover,.map a:focus-visible{outline:2px solid var(--ink);outline-offset:-2px}@container (max-width:58px) or (max-height:40px){.map a span{display:none}.map a b{font-size:11px}}
@container (max-width:36px) or (max-height:16px){.map a b{display:none}}
.key{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted)}.key i{width:140px;height:10px;border-radius:3px;
background:linear-gradient(90deg,color-mix(in srgb,var(--accent) 8%,var(--panel)),color-mix(in srgb,var(--accent) 75%,var(--panel)))}
.heat td+td,.heat th+th{text-align:center;min-width:72px}.heat td.on{outline:2px solid var(--ink);outline-offset:-2px;font-weight:700}
@media(max-width:600px){.map{aspect-ratio:.85}}"""


def squarify(sizes, x, y, w, h):
    """Chia hình chữ nhật theo `sizes` (giảm dần), ô càng vuông càng tốt. Trả danh sách (x, y, rộng, cao)."""
    sizes, out = [s * w * h / sum(sizes) for s in sizes], []
    while sizes:
        short = min(w, h)

        def worst(row):
            side = sum(row) / short
            return max(max(side * side / a, a / side ** 2) for a in row)

        n = 1
        while n < len(sizes) and worst(sizes[:n + 1]) <= worst(sizes[:n]):
            n += 1
        row, sizes = sizes[:n], sizes[n:]
        thick, at = sum(row) / short, 0.0
        for a in row:
            long = a / thick
            out.append((x, y + at, thick, long) if w >= h else (x + at, y, long, thick))
            at += long
        if w >= h:
            x, w = x + thick, w - thick
        else:
            y, h = y + thick, h - thick
    return out


def treemap(items, wide=2.1):
    """items: [(nhóm, mã, tỷ trọng, độ đậm 0..1, dòng phụ, chú thích)]. Cùng nhóm nằm cạnh nhau; bấm thì nhảy tới #ma-<mã>."""
    groups = {}
    for item in items:
        groups.setdefault(item[0], []).append(item)
    order = sorted(groups.values(), key=lambda g: -sum(i[2] for i in g))
    out = []
    for group, box in zip(order, squarify([sum(i[2] for i in g) for g in order], 0, 0, wide, 1)):
        group = sorted(group, key=lambda i: -i[2])
        for (_, name, _, shade, sub, title), (x, y, w, h) in zip(group, squarify([i[2] for i in group], *box)):
            out.append(f"<div style='left:{x / wide:.3%};top:{y:.3%};width:{w / wide:.3%};height:{h:.3%}'>"
                       f"<a href='#ma-{name}' title='{escape(title)}' aria-label='{escape(title)}' style='--v:{8 + 67 * shade:.0f}%'><b>{name}</b><span>{sub}</span></a></div>")
    return "<div class='map'>" + "".join(out) + "</div>"


def heatmap(table, text, on=None, corner=""):
    """Bảng ô màu một chiều (đậm = lớn). on: (hàng, cột) đang dùng, có viền."""
    low, high = float(table.min().min()), float(table.max().max())
    head = "".join(f"<th>{escape(str(c))}</th>" for c in table.columns)
    rows = "".join(
        f"<tr><td>{escape(str(i))}</td>" + "".join(
            "<td>–</td>" if pd.isna(v) else f"<td class='{'on' if (i, c) == on else ''}' style='background:color-mix(in srgb,var(--accent) {8 + 62 * (v - low) / (high - low or 1):.0f}%,var(--bg))'>"
            f"{text(v)}</td>" for c, v in row.items()) + "</tr>" for i, row in table.iterrows())
    return f"<div class='wide'><table class='heat'><thead><tr><th>{corner}</th>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def html(fig, height=340, **axes):
    fig.update_layout(template="plotly_white", height=height, separators=",.", hovermode=axes.pop("hovermode", "x unified"),
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0}, margin={"l": 56, "r": 12, "t": 40, "b": 44},
                      bargap=0.25, showlegend=len([t for t in fig.data if t.showlegend is not False]) > 1)
    fig.update_xaxes(fixedrange=True, **axes.pop("x", {}))
    fig.update_yaxes(fixedrange=True, **axes.pop("y", {}))
    return fig.to_html(full_html=False, include_plotlyjs=False, config={"responsive": True, "displayModeBar": False})


def lines(series, height=340, hover="%{y:.2f}", **axes):
    """series: [(tên, Series, màu, kiểu nét)]."""
    fig = go.Figure()
    for name, s, color, dash in series:
        fig.add_scatter(x=s.index, y=s.to_numpy(), name=name, mode="lines", line={"color": color, "width": 2, "dash": dash}, hovertemplate=hover)
    return html(fig, height, **axes)


def mark(fig, x, text, color=ORANGE):
    """Vạch dọc có chữ, dùng cho phân phối."""
    fig.add_vline(x=x, line={"color": color, "width": 2}, annotation={"text": text, "showarrow": False, "yref": "paper", "y": 1.06})
