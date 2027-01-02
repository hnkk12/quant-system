"""Chi phí một lần khớp. Đơn vị: USD; tham số lấy từ một mục thị trường của costs.yaml."""
import copy
import math

MARKETS = ("stocks", "crypto_spot", "crypto_futures")
COMPONENTS = ("commission", "tax", "spread", "impact")
SCALED_KEYS = ("commission_bps", "sec_fee_sell_bps", "taf_sell_per_share_usd", "taf_max_per_trade_usd",
               "half_spread_bps", "impact_coef", "tax_bps")


def scale_costs(costs, multiplier):
    """Bản sao costs với mọi chi phí nhân `multiplier` (kịch bản chi phí gấp đôi: costs['stress_multiplier'])."""
    out = copy.deepcopy(costs)
    for market in MARKETS:
        for key in SCALED_KEYS:
            if key in out.get(market, {}):
                out[market][key] *= multiplier
    return out


def trade_costs(section, side, notional, shares, adv=None, sigma=None):
    """notional: giá trị trước chi phí; shares: số cổ phiếu (cho phí TAF); adv: USD/ngày; sigma: theo ngày.

    Thiếu adv hoặc sigma thì impact = 0 (thanh lý mã hết giá).
    """
    tax = notional * section.get("tax_bps", 0) / 1e4
    if side == "sell":
        tax += notional * section.get("sec_fee_sell_bps", 0) / 1e4
        taf = shares * section.get("taf_sell_per_share_usd", 0)
        tax += min(taf, section.get("taf_max_per_trade_usd", math.inf))
    impact = 0.0
    if adv and adv > 0 and sigma and sigma > 0:
        impact = notional * section.get("impact_coef", 0) * sigma * math.sqrt(notional / adv)
    return {
        "commission": notional * section.get("commission_bps", 0) / 1e4,
        "tax": tax,
        "spread": notional * section.get("half_spread_bps", 0) / 1e4,
        "impact": impact,
    }
