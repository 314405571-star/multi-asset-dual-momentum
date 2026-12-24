# 克隆自聚宽文章：https://www.joinquant.com/post/68803
# 标题：多资产双动量ETF策略（月调仓）
# 作者：estivation

from jqdata import *
import math
import numpy as np
import pandas as pd
import builtins


CONFIG = {
    "benchmark": "000300.XSHG",
    "prepare_time": "14:40",
    "sell_time": "14:45",
    "buy_time": "14:50",
    "lot_size": 100,
    "min_trade_value": 2500.0,
    "lookback_days": 260,
    "top_n_risky": 3,
    "target_portfolio_vol": 0.12,
    "max_risky_exposure": 1.00,
    "min_risky_exposure": 0.00,
    "min_defensive_bond_weight": 0.0,
    "min_defensive_trade_weight": 0.08,
    "max_single_risky_weight": 0.75,
    "score_weights": {
        "ret21": 0.40,
        "ret63": 0.30,
        "ret126": 0.20,
        "ret252": 0.10,
    },
    "universe": {
        "risky": [
            ("510300.XSHG", "沪深300ETF"),
            ("510500.XSHG", "中证500ETF"),
            ("159915.XSHE", "创业板ETF"),
            ("513100.XSHG", "纳指ETF"),
            ("513500.XSHG", "标普500ETF"),
            ("518880.XSHG", "黄金ETF"),
        ],
        "defensive": [
            ("511010.XSHG", "国债ETF"),
            ("511880.XSHG", "银华日利"),
        ],
    },
}


def initialize(context):
    set_benchmark(CONFIG["benchmark"])
    set_option("avoid_future_data", True)
    set_option("use_real_price", True)
    log.set_level("order", "error")

    fund_cost = OrderCost(
        open_tax=0,
        close_tax=0,
        open_commission=0.00015,
        close_commission=0.00015,
        close_today_commission=0,
        min_commission=5,
    )
    set_order_cost(fund_cost, type="fund")
    set_order_cost(fund_cost, type="stock")
    set_slippage(FixedSlippage(0.0005), type="fund")
    set_slippage(FixedSlippage(0.0005), type="stock")

    risky = CONFIG["universe"]["risky"]
    defensive = CONFIG["universe"]["defensive"]
    g.risky_assets = [code for code, _ in risky]
    g.defensive_assets = [code for code, _ in defensive]
    g.all_assets = g.risky_assets + g.defensive_assets
    g.asset_name = dict(risky + defensive)
    g.last_targets = {}
    g.last_signal_month = None
    g.pending_targets = {}
    g.pending_detail = {}
    g.pending_month_key = None

    run_monthly(rebalance, 1, CONFIG["prepare_time"])
    run_monthly(execute_rebalance_sells, 1, CONFIG["sell_time"])
    run_monthly(execute_rebalance_buys, 1, CONFIG["buy_time"])


def rebalance(context):
    signal_month = _signal_month(context)
    if getattr(g, "last_signal_month", None) == signal_month:
        return

    close_df = _get_close_matrix(g.all_assets, context.previous_date, CONFIG["lookback_days"])
    if close_df.empty:
        log.warn("close matrix empty, liquidating.")
        _trade_to_targets(context, {})
        g.last_signal_month = signal_month
        return

    metrics = _build_metrics(close_df)
    if metrics.empty:
        log.warn("metrics empty, liquidating.")
        _trade_to_targets(context, {})
        g.last_signal_month = signal_month
        return

    targets, detail = _build_portfolio(metrics, close_df)
    _log_signal_snapshot(context, detail, targets)
    g.pending_targets = dict(targets or {})
    g.pending_detail = dict(detail or {})
    g.pending_month_key = signal_month
    g.last_signal_month = signal_month


def execute_rebalance_sells(context):
    month_key = _signal_month(context)
    if month_key is None:
        return
    if getattr(g, "pending_month_key", None) != month_key:
        return
    _trade_to_targets(context, getattr(g, "pending_targets", {}) or {}, phase="sell")


def execute_rebalance_buys(context):
    month_key = _signal_month(context)
    if month_key is None:
        return
    if getattr(g, "pending_month_key", None) != month_key:
        return
    _trade_to_targets(context, getattr(g, "pending_targets", {}) or {}, phase="buy")
    g.last_targets = dict(getattr(g, "pending_targets", {}) or {})
    g.pending_targets = {}
    g.pending_detail = {}
    g.pending_month_key = None


def _build_portfolio(metrics, close_df):
    risky_metrics = metrics.loc[[c for c in g.risky_assets if c in metrics.index]].copy()
    defensive_metrics = metrics.loc[[c for c in g.defensive_assets if c in metrics.index]].copy()
    canary_scale, canary_good_frac, canary_state = _compute_canary_scale(risky_metrics)

    risky_candidates = risky_metrics[risky_metrics["pass_abs"]].copy()
    risky_candidates = risky_candidates[risky_candidates["score"] > 0].copy()
    risky_candidates = risky_candidates.sort_values(["score", "ret63", "ret21"], ascending=False)

    selected = risky_candidates.head(int(CONFIG["top_n_risky"])).copy()

    if selected.empty:
        risky_exposure = 0.0
        risky_weights = {}
    else:
        raw = 1.0 / selected["vol63"].clip(lower=1e-6)
        raw = raw / raw.sum()
        risky_weights = {code: float(raw.loc[code]) for code in selected.index.tolist()}
        risky_exposure = _compute_risky_exposure(
            selected.index.tolist(),
            close_df,
            risky_weights,
            canary_scale=float(canary_scale),
        )

    risky_targets = {}
    for code, w in risky_weights.items():
        risky_targets[code] = float(w) * float(risky_exposure)
    risky_targets = _cap_total_weights(
        risky_targets,
        cap=float(CONFIG.get("max_single_risky_weight", 0.45) or 0.45),
    )

    defensive_targets = _build_defensive_targets(
        defensive_metrics,
        residual=max(0.0, 1.0 - builtins.sum(risky_targets.values())),
    )
    targets = {}
    for code, w in risky_targets.items():
        targets[code] = float(w)
    for code, w in defensive_targets.items():
        targets[code] = targets.get(code, 0.0) + float(w)

    targets = {code: float(w) for code, w in targets.items() if float(w) > 0.001}
    s = float(builtins.sum(targets.values()))
    if s > 1.000001:
        targets = {code: float(w) / s for code, w in targets.items()}

    detail = {
        "risky_metrics": risky_metrics,
        "defensive_metrics": defensive_metrics,
        "selected_risky": selected,
        "risky_exposure": float(risky_exposure),
        "canary_scale": float(canary_scale),
        "canary_good_frac": float(canary_good_frac),
        "canary_state": str(canary_state),
        "defensive_choice": list(defensive_targets.keys()),
    }
    return targets, detail


def _build_defensive_targets(defensive_metrics, residual):
    residual = max(0.0, float(residual))
    if residual <= 0:
        return {}
    if defensive_metrics.empty:
        return {}
    if residual < float(CONFIG.get("min_defensive_trade_weight", 0.08) or 0.08):
        return {}

    bond = "511010.XSHG"
    cash = "511880.XSHG"
    bond_ok = False
    bond_row = None
    cash_row = None
    if bond in defensive_metrics.index:
        bond_row = defensive_metrics.loc[bond]
        bond_ok = bool(bond_row["pass_abs"]) and float(bond_row["ret63"]) > 0 and float(bond_row["score"]) > -0.2
    if cash in defensive_metrics.index:
        cash_row = defensive_metrics.loc[cash]

    if bond_ok and bond_row is not None:
        cash_ret63 = float(cash_row["ret63"]) if cash_row is not None else -1e9
        if float(bond_row["ret63"]) >= cash_ret63:
            return {bond: float(residual)}
    return {cash: float(residual)}


def _compute_risky_exposure(selected_codes, close_df, risky_weights, canary_scale=1.0):
    n_sel = len(selected_codes)
    if n_sel <= 0:
        return 0.0

    if n_sel == 1:
        breadth_scale = 0.75
    elif n_sel == 2:
        breadth_scale = 0.90
    else:
        breadth_scale = 1.00

    ret_df = close_df[selected_codes].pct_change().dropna().tail(60)
    if ret_df.empty:
        vol_scale = 0.75
    else:
        cov = ret_df.cov().values
        w = np.array([float(risky_weights.get(c, 0.0)) for c in selected_codes], dtype=float)
        port_var = float(np.dot(w.T, np.dot(cov, w)))
        est_vol = math.sqrt(max(port_var, 0.0)) * math.sqrt(252.0)
        target_vol = float(CONFIG.get("target_portfolio_vol", 0.12) or 0.12)
        if est_vol <= 1e-8:
            vol_scale = 1.0
        else:
            vol_scale = min(1.0, target_vol / est_vol)

    exposure = float(breadth_scale) * float(vol_scale) * float(canary_scale)
    exposure = min(float(CONFIG["max_risky_exposure"]), exposure)
    exposure = max(float(CONFIG["min_risky_exposure"]), exposure)
    return float(exposure)


def _compute_canary_scale(risky_metrics):
    if risky_metrics is None or risky_metrics.empty:
        return 0.0, 0.0, "empty"

    good = (
        (risky_metrics["ret21"] > 0)
        & (risky_metrics["last"] > risky_metrics["ma60"])
    )
    frac = float(good.mean())
    avg_ret21 = float(risky_metrics["ret21"].mean())
    below_ma_frac = float((risky_metrics["last"] < risky_metrics["ma60"]).mean())

    if frac <= 0.17 and avg_ret21 <= -0.06 and below_ma_frac >= 0.80:
        scale = 0.25
        state = "hard_risk_off"
    elif frac <= 0.34 and avg_ret21 <= -0.04 and below_ma_frac >= 0.67:
        scale = 0.50
        state = "medium_risk_off"
    elif frac <= 0.50 and avg_ret21 <= -0.02 and below_ma_frac >= 0.50:
        scale = 0.75
        state = "soft_risk_off"
    else:
        scale = 1.00
        state = "normal"
    return float(scale), float(frac), str(state)


def _cap_total_weights(weight_map, cap=0.45):
    if not weight_map:
        return {}
    cap = max(0.0, min(1.0, float(cap)))
    weights = {k: float(v) for k, v in weight_map.items()}
    weights = {k: min(float(v), cap) for k, v in weights.items()}
    return weights


def _build_metrics(close_df):
    rows = []
    for code in close_df.columns:
        s = close_df[code].dropna()
        if len(s) < 252:
            continue
        px = s.values.astype(float)
        last = float(px[-1])
        ma200 = float(np.mean(px[-200:]))
        ma120 = float(np.mean(px[-120:]))
        ma60 = float(np.mean(px[-60:]))
        ret21 = float(px[-1] / px[-22] - 1.0)
        ret63 = float(px[-1] / px[-64] - 1.0)
        ret126 = float(px[-1] / px[-127] - 1.0)
        ret252 = float(px[-1] / px[-253] - 1.0)
        rets = pd.Series(px).pct_change().dropna()
        vol21 = float(rets.tail(21).std() * math.sqrt(252.0))
        vol63 = float(rets.tail(63).std() * math.sqrt(252.0))
        dd63 = float(px[-1] / np.max(px[-63:]) - 1.0)
        trend_q = _trend_quality(px[-120:])

        score_weights = CONFIG["score_weights"]
        raw_mom = (
            float(score_weights["ret21"]) * ret21
            + float(score_weights["ret63"]) * ret63
            + float(score_weights["ret126"]) * ret126
            + float(score_weights["ret252"]) * ret252
        )
        score = raw_mom / max(vol63, 1e-6)

        pass_abs = bool((last > ma200) and (ret252 > 0) and (trend_q > 0))

        rows.append(
            {
                "code": code,
                "name": g.asset_name.get(code, code),
                "last": last,
                "ma60": ma60,
                "ma120": ma120,
                "ma200": ma200,
                "ret21": ret21,
                "ret63": ret63,
                "ret126": ret126,
                "ret252": ret252,
                "vol21": vol21,
                "vol63": vol63,
                "dd63": dd63,
                "trend_quality": trend_q,
                "score": score,
                "pass_abs": pass_abs,
            }
        )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows).set_index("code").sort_index()
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df


def _trend_quality(prices):
    y = np.log(np.asarray(prices, dtype=float))
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    annualized = float(np.exp(slope * 250.0) - 1.0)
    annualized = max(-1.0, min(annualized, 5.0))
    r2 = max(0.0, min(r2, 1.0))
    return float(annualized * r2)


def _trade_to_targets(context, targets, phase="all"):
    total_value = float(context.portfolio.total_value)
    held = list(context.portfolio.positions.keys())
    all_codes = list(dict.fromkeys(held + list(targets.keys())))

    if phase in ("sell", "all"):
        for code in all_codes:
            target_weight = float(targets.get(code, 0.0) or 0.0)
            target_value = total_value * target_weight
            current_value = _position_value(context, code)
            if target_value < current_value - float(CONFIG["min_trade_value"]):
                _order_target_value_safe(context, code, target_value)

    if phase in ("buy", "all"):
        buy_plan = []
        for code, target_weight in targets.items():
            target_value = total_value * float(target_weight)
            current_value = _position_value(context, code)
            gap = target_value - current_value
            if gap > float(CONFIG["min_trade_value"]):
                buy_plan.append((code, gap, target_value))
        buy_plan.sort(key=lambda x: float(x[1]), reverse=True)
        for code, _gap, target_value in buy_plan:
            _order_target_value_safe(context, code, target_value)


def _position_value(context, security):
    pos = _get_position(context, security)
    if pos is None:
        return 0.0
    try:
        v = getattr(pos, "value", None)
        if v is not None:
            return float(v)
    except Exception:
        pass
    try:
        amount = float(getattr(pos, "total_amount", 0.0) or 0.0)
        avg_cost = float(getattr(pos, "avg_cost", 0.0) or 0.0)
        return amount * avg_cost
    except Exception:
        return 0.0


def _order_target_value_safe(context, security, target_value):
    pos = _get_position(context, security)
    current_value = _position_value(context, security)
    if target_value <= 0:
        try:
            current_amount = int(getattr(pos, "total_amount", 0) or 0) if pos is not None else 0
        except Exception:
            current_amount = 0
        if current_amount > 0:
            order_target_value(security, 0)
        return

    trade_value = abs(float(target_value) - float(current_value))
    if trade_value < float(CONFIG["min_trade_value"]):
        return

    try:
        current = get_current_data()
        if security in current:
            if bool(getattr(current[security], "paused", False)):
                return
    except Exception:
        pass
    order_target_value(security, float(target_value))


def _get_position(context, security):
    try:
        positions = getattr(getattr(context, "portfolio", None), "positions", None)
        if positions is None:
            return None
        if security in positions:
            return positions[security]
        return None
    except Exception:
        return None


def _get_close_matrix(securities, end_date, count):
    if not securities:
        return pd.DataFrame()
    try:
        df = get_price(
            securities,
            end_date=end_date,
            frequency="1d",
            fields=["close"],
            count=int(count),
            panel=False,
        )
    except Exception:
        return pd.DataFrame()

    if df is None:
        return pd.DataFrame()

    if isinstance(df, pd.DataFrame) and ("code" in df.columns) and ("time" in df.columns):
        dfx = df.copy()
        dfx["time"] = pd.to_datetime(dfx["time"]).dt.date
        mat = dfx.pivot(index="time", columns="code", values="close").sort_index()
        return mat.dropna(axis=1, how="all")

    if isinstance(df, pd.DataFrame) and ("close" in df.columns) and len(securities) == 1:
        code = securities[0]
        dfx = df.copy()
        idx = pd.to_datetime(dfx["time"]).dt.date if "time" in dfx.columns else range(len(dfx))
        return pd.DataFrame({code: dfx["close"].values}, index=idx)

    return pd.DataFrame()


def _signal_month(context):
    dt = getattr(context, "current_dt", None)
    if dt is None:
        return None
    return "{}-{:02d}".format(int(dt.year), int(dt.month))


def _log_signal_snapshot(context, detail, targets):
    risky = detail.get("selected_risky", pd.DataFrame())
    exposure = float(detail.get("risky_exposure", 0.0))
    canary_scale = float(detail.get("canary_scale", 0.0))
    canary_state = str(detail.get("canary_state", ""))
    defensive_choice = detail.get("defensive_choice", [])
    risky_codes = []
    if risky is not None and not risky.empty:
        risky_codes = list(risky.index)

    log.info(
        "dt={} exp={:.0%} state={} scale={:.0%} risky={} defensive={}".format(
            str(getattr(context, "current_dt", "")),
            exposure,
            canary_state,
            canary_scale,
            str(risky_codes),
            str(defensive_choice),
        )
    )
