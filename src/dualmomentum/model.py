"""Multi-asset dual momentum with a volatility target — pure standard library.

The monthly signal has four layers:

1. **Metrics** for every asset from the trailing 260 daily closes:

       ret21, ret63, ret126, ret252        momentum at four horizons
       vol63                               annualised 63-day volatility
       trend_quality = (exp(slope·250) − 1) × R²   log-price fit over 120 days
       score = (0.40·ret21 + 0.30·ret63 + 0.20·ret126 + 0.10·ret252) / vol63
       pass_abs = last > MA200 and ret252 > 0 and trend_quality > 0

2. **Canary** — how many risky assets are "good" (ret21 > 0 and price > MA60):

       hard risk-off    good ≤ 17%  and avg ret21 ≤ −6%  and below MA60 ≥ 80%  → ×0.25
       medium risk-off  good ≤ 34%  and avg ret21 ≤ −4%  and below MA60 ≥ 67%  → ×0.50
       soft risk-off    good ≤ 50%  and avg ret21 ≤ −2%  and below MA60 ≥ 50%  → ×0.75
       normal                                                                → ×1.00

3. **Exposure** for the top-3 risky picks (equal score rank, inverse-vol weights):

       breadth  = 0.75 / 0.90 / 1.00 for 1 / 2 / 3 names
       vol      = min(1, 0.12 / estimated portfolio vol over 60 days)
       exposure = breadth × vol × canary

4. **Defensive sleeve** — whatever is left: bond (511010) if it passes the same
   absolute filter and beats cash; otherwise money-market (511880). A residual
   below 8% is not traded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = [
    "Config", "AssetMetrics", "trend_quality", "compute_metrics",
    "canary", "build_portfolio", "DEFAULT_CONFIG",
]

RISKY = (
    ("510300.XSHG", "沪深300ETF"),
    ("510500.XSHG", "中证500ETF"),
    ("159915.XSHE", "创业板ETF"),
    ("513100.XSHG", "纳指ETF"),
    ("513500.XSHG", "标普500ETF"),
    ("518880.XSHG", "黄金ETF"),
)
DEFENSIVE = (
    ("511010.XSHG", "国债ETF"),
    ("511880.XSHG", "银华日利"),
)


@dataclass(frozen=True)
class Config:
    lookback_days: int = 260
    top_n_risky: int = 3
    target_portfolio_vol: float = 0.12
    max_risky_exposure: float = 1.00
    min_risky_exposure: float = 0.00
    min_defensive_trade_weight: float = 0.08
    max_single_risky_weight: float = 0.75
    w_ret21: float = 0.40
    w_ret63: float = 0.30
    w_ret126: float = 0.20
    w_ret252: float = 0.10
    bond_code: str = "511010.XSHG"
    cash_code: str = "511880.XSHG"
    risky: tuple = RISKY
    defensive: tuple = DEFENSIVE


DEFAULT_CONFIG = Config()


@dataclass(frozen=True)
class AssetMetrics:
    code: str
    last: float
    ma60: float
    ma120: float
    ma200: float
    ret21: float
    ret63: float
    ret126: float
    ret252: float
    vol21: float
    vol63: float
    dd63: float
    trend_quality: float
    score: float
    pass_abs: bool


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _stdev(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def _returns(prices: Sequence[float]) -> list[float]:
    return [prices[i] / prices[i - 1] - 1.0
            for i in range(1, len(prices)) if prices[i - 1]]


def trend_quality(prices: Sequence[float]) -> float:
    """Annualised log-price slope × R² over the window, both clipped."""
    n = len(prices)
    if n < 3 or any(p <= 0 for p in prices):
        return 0.0
    y = [math.log(p) for p in prices]
    x_mean = (n - 1) / 2.0
    y_mean = sum(y) / n
    sxx = sum((i - x_mean) ** 2 for i in range(n))
    sxy = sum((i - x_mean) * (yi - y_mean) for i, yi in enumerate(y))
    slope = sxy / sxx if sxx else 0.0
    intercept = y_mean - slope * x_mean
    ss_res = sum((yi - (slope * i + intercept)) ** 2 for i, yi in enumerate(y))
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    annualized = math.exp(slope * 250.0) - 1.0
    annualized = max(-1.0, min(annualized, 5.0))
    r2 = max(0.0, min(r2, 1.0))
    return annualized * r2


def compute_metrics(code: str, closes: Sequence[float],
                    cfg: Config = DEFAULT_CONFIG) -> AssetMetrics | None:
    """Metrics for one asset; ``None`` when there are fewer than 252 closes."""
    if len(closes) < 252:
        return None
    px = [float(v) for v in closes]
    last = px[-1]
    ma60 = _mean(px[-60:])
    ma120 = _mean(px[-120:])
    ma200 = _mean(px[-200:])
    ret21 = px[-1] / px[-22] - 1.0
    ret63 = px[-1] / px[-64] - 1.0
    ret126 = px[-1] / px[-127] - 1.0
    ret252 = px[-1] / px[-253] - 1.0
    rets = _returns(px)
    vol21 = _stdev(rets[-21:]) * math.sqrt(252.0)
    vol63 = _stdev(rets[-63:]) * math.sqrt(252.0)
    dd63 = px[-1] / max(px[-63:]) - 1.0
    quality = trend_quality(px[-120:])

    raw = (cfg.w_ret21 * ret21 + cfg.w_ret63 * ret63
           + cfg.w_ret126 * ret126 + cfg.w_ret252 * ret252)
    score = raw / max(vol63, 1e-6)
    pass_abs = bool(last > ma200 and ret252 > 0 and quality > 0)
    return AssetMetrics(code=code, last=last, ma60=ma60, ma120=ma120, ma200=ma200,
                        ret21=ret21, ret63=ret63, ret126=ret126, ret252=ret252,
                        vol21=vol21, vol63=vol63, dd63=dd63,
                        trend_quality=quality, score=score, pass_abs=pass_abs)


def canary(risky: Sequence[AssetMetrics]) -> tuple[float, float, str]:
    """Scale for the canary score, the share of good assets, and the state name."""
    if not risky:
        return 0.0, 0.0, "empty"
    good = [m for m in risky if m.ret21 > 0 and m.last > m.ma60]
    frac = len(good) / len(risky)
    avg_ret21 = _mean([m.ret21 for m in risky])
    below = sum(1 for m in risky if m.last < m.ma60) / len(risky)

    if frac <= 0.17 and avg_ret21 <= -0.06 and below >= 0.80:
        return 0.25, frac, "hard_risk_off"
    if frac <= 0.34 and avg_ret21 <= -0.04 and below >= 0.67:
        return 0.50, frac, "medium_risk_off"
    if frac <= 0.50 and avg_ret21 <= -0.02 and below >= 0.50:
        return 0.75, frac, "soft_risk_off"
    return 1.00, frac, "normal"


def _portfolio_vol(selected: Sequence[AssetMetrics], weights: Mapping[str, float],
                   returns_by_code: Mapping[str, Sequence[float]], window: int = 60) -> float:
    """Annualised vol of the weighted basket using the last ``window`` returns."""
    series = [list(returns_by_code.get(m.code, []))[-window:] for m in selected]
    if any(len(s) < 2 for s in series):
        return 0.0
    n = min(len(s) for s in series)
    series = [s[-n:] for s in series]
    w = [weights.get(m.code, 0.0) for m in selected]

    total = 0.0
    for i in range(len(selected)):
        for j in range(len(selected)):
            xi, xj = series[i], series[j]
            mi, mj = _mean(xi), _mean(xj)
            cov = sum((a - mi) * (b - mj) for a, b in zip(xi, xj)) / (n - 1)
            total += w[i] * w[j] * cov
    return math.sqrt(max(total, 0.0)) * math.sqrt(252.0)


def build_portfolio(metrics: Mapping[str, AssetMetrics],
                    returns_by_code: Mapping[str, Sequence[float]],
                    cfg: Config = DEFAULT_CONFIG) -> tuple[dict[str, float], dict]:
    """Target weights from one month's metrics. Returns ``(targets, detail)``."""
    risky = [metrics[c] for c, _ in cfg.risky if c in metrics]
    defensive = [metrics[c] for c, _ in cfg.defensive if c in metrics]
    scale, good_frac, state = canary(risky)

    candidates = sorted(
        [m for m in risky if m.pass_abs and m.score > 0],
        key=lambda m: (m.score, m.ret63, m.ret21), reverse=True,
    )
    selected = candidates[: cfg.top_n_risky]

    if not selected:
        exposure = 0.0
        risky_weights: dict[str, float] = {}
    else:
        raw = {m.code: 1.0 / max(m.vol63, 1e-6) for m in selected}
        total = sum(raw.values())
        risky_weights = {c: v / total for c, v in raw.items()}

        breadth = 0.75 if len(selected) == 1 else (0.90 if len(selected) == 2 else 1.00)
        est_vol = _portfolio_vol(selected, risky_weights, returns_by_code)
        vol_scale = 1.0 if est_vol <= 1e-8 else min(1.0, cfg.target_portfolio_vol / est_vol)
        exposure = breadth * vol_scale * scale
        exposure = max(cfg.min_risky_exposure, min(cfg.max_risky_exposure, exposure))

    risky_targets = {c: w * exposure for c, w in risky_weights.items()}
    cap = max(0.0, min(1.0, cfg.max_single_risky_weight))
    risky_targets = {c: min(w, cap) for c, w in risky_targets.items()}

    residual = max(0.0, 1.0 - sum(risky_targets.values()))
    defensive_targets: dict[str, float] = {}
    if residual >= cfg.min_defensive_trade_weight and defensive:
        by_code = {m.code: m for m in defensive}
        bond = by_code.get(cfg.bond_code)
        cash = by_code.get(cfg.cash_code)
        bond_ok = (bond is not None and bond.pass_abs and bond.ret63 > 0 and bond.score > -0.2)
        if bond_ok and (cash is None or bond.ret63 >= cash.ret63):
            defensive_targets[cfg.bond_code] = residual
        elif cash is not None:
            defensive_targets[cfg.cash_code] = residual

    targets = dict(risky_targets)
    for code, w in defensive_targets.items():
        targets[code] = targets.get(code, 0.0) + w
    targets = {c: w for c, w in targets.items() if w > 0.001}
    total = sum(targets.values())
    if total > 1.000001:
        targets = {c: w / total for c, w in targets.items()}

    detail = {
        "selected": [m.code for m in selected],
        "risky_weights": risky_weights,
        "risky_exposure": exposure,
        "canary_scale": scale,
        "canary_good_frac": good_frac,
        "canary_state": state,
        "defensive": list(defensive_targets.keys()),
        "risky_metrics": risky,
    }
    return targets, detail
