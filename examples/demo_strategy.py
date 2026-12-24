"""Offline demo: eight synthetic ETFs, the monthly dual-momentum signal, five figures.

No network. The six risky assets share a regime-switching market factor with
different betas; the two defensive ones are nearly flat. Every month the
signal is recomputed from the trailing 260 closes and the book is traded back.

    python examples/demo_strategy.py
"""

from __future__ import annotations

import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.dualmomentum.model import (  # noqa: E402
    DEFAULT_CONFIG,
    Config,
    build_portfolio,
    compute_metrics,
)

FIG_DIR = Path(__file__).resolve().parent / "figures"
START = date(2019, 1, 2)
END = date(2024, 12, 31)
SEED = 11

SURFACE, INK, SECOND, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASELINE = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6", "#d03b3b")

NAMES = {
    "510300.XSHG": "CSI 300", "510500.XSHG": "CSI 500", "159915.XSHE": "ChiNext",
    "513100.XSHG": "Nasdaq 100", "513500.XSHG": "S&P 500", "518880.XSHG": "Gold",
    "511010.XSHG": "Treasury bond", "511880.XSHG": "Money market",
}
COLORS = {
    "510300.XSHG": BLUE, "510500.XSHG": ORANGE, "159915.XSHE": RED,
    "513100.XSHG": AQUA, "513500.XSHG": YELLOW, "518880.XSHG": VIOLET,
    "511010.XSHG": MUTED, "511880.XSHG": BASELINE,
}

# code -> (beta, vol, drift, start price)
ASSETS = {
    "510300.XSHG": (1.00, 0.0110, 0.00010, 4.0),
    "510500.XSHG": (1.15, 0.0130, 0.00005, 5.5),
    "159915.XSHE": (1.30, 0.0170, 0.00015, 2.2),
    "513100.XSHG": (0.35, 0.0150, 0.00055, 3.0),
    "513500.XSHG": (0.30, 0.0110, 0.00045, 2.8),
    "518880.XSHG": (-0.05, 0.0090, 0.00030, 4.5),
    "511010.XSHG": (0.00, 0.0012, 0.00012, 110.0),
    "511880.XSHG": (0.00, 0.00015, 0.00007, 100.0),
}
BENCH = "510300.XSHG"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": SECOND,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": SECOND,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
}


def trading_days(start: date, end: date) -> list[str]:
    out, day = [], start
    while day <= end:
        if day.weekday() < 5:
            out.append(day.isoformat())
        day += timedelta(days=1)
    return out


def build_market(seed: int = SEED):
    rng = random.Random(seed)
    days = trading_days(START, END)
    factor = []
    for i, d in enumerate(days):
        year = int(d[:4])
        mu = {2019: 0.0010, 2020: 0.0009, 2021: 0.0002, 2022: -0.0014,
              2023: -0.0002, 2024: 0.0009}[year]
        vol = 0.0115 if year != 2022 else 0.0140
        factor.append(mu + vol * rng.gauss(0, 1))

    closes: dict[str, list[float]] = {}
    for code, (beta, vol, drift, start) in ASSETS.items():
        price = start
        series = []
        for i in range(len(days)):
            shock = vol * rng.gauss(0, 1) + beta * (factor[i] - 0.0005) * 0.9
            price = max(0.3, price * math.exp(drift + shock))
            series.append(round(price, 4))
        closes[code] = series
    return days, closes


# --------------------------------------------------------------------- engine
class Book:
    def __init__(self, cash: float) -> None:
        self.cash = cash
        self.shares: dict[str, int] = {}

    def value(self, prices: dict[str, float]) -> float:
        return self.cash + sum(sh * prices.get(c, 0.0) for c, sh in self.shares.items())


def rebalance(book: Book, targets: dict[str, float], prices: dict[str, float],
              cost_rate: float, lot: int = 100, min_trade: float = 2500.0) -> None:
    total = book.value(prices)
    # sells first
    for code in list(book.shares):
        target = total * targets.get(code, 0.0)
        held = book.shares.get(code, 0) * prices[code]
        if held - target > min_trade:
            shares = min(book.shares[code], int((held - target) / prices[code] / lot) * lot)
            if shares > 0:
                proceeds = shares * prices[code]
                book.cash += proceeds * (1 - cost_rate)
                book.shares[code] -= shares
                if book.shares[code] == 0:
                    del book.shares[code]
    # buys, largest gap first
    gaps = []
    for code, w in targets.items():
        gap = total * w - book.shares.get(code, 0) * prices[code]
        if gap > min_trade:
            gaps.append((code, gap))
    gaps.sort(key=lambda x: -x[1])
    for code, gap in gaps:
        price = prices[code]
        shares = int(min(gap, book.cash) / price / lot) * lot
        while shares > 0 and shares * price * (1 + cost_rate) > book.cash:
            shares -= lot
        if shares > 0:
            book.cash -= shares * price * (1 + cost_rate)
            book.shares[code] = book.shares.get(code, 0) + shares


def run(days, closes, cfg: Config = DEFAULT_CONFIG, cost_rate: float = 0.00065,
        start_cash: float = 1_000_000.0):
    codes = list(closes)
    book = Book(start_cash)
    equity, weights, exposure, states, details = [], [], [], [], []
    first_prices = None

    for i, day in enumerate(days):
        prices = {c: closes[c][i] for c in codes}
        new_month = i > 0 and day[:7] != days[i - 1][:7]
        if i >= cfg.lookback_days and new_month:
            metrics = {}
            for c in codes:
                m = compute_metrics(c, [closes[c][j] for j in range(i - cfg.lookback_days, i)], cfg)
                if m is not None:
                    metrics[c] = m
            rets = {c: [closes[c][j] / closes[c][j - 1] - 1.0
                        for j in range(max(1, i - 60), i)] for c in codes}
            targets, detail = build_portfolio(metrics, rets, cfg)
            rebalance(book, targets, prices, cost_rate)
            exposure.append(detail["risky_exposure"])
            states.append(detail["canary_state"])
            details.append((day, detail, targets, dict(metrics)))
            if first_prices is None:
                first_prices = i

        total = book.value(prices)
        equity.append(total)
        weights.append({c: book.shares.get(c, 0) * prices[c] / total if total else 0.0
                        for c in codes})
    return {"equity": equity, "weights": weights, "rebalance_days": [d[0] for d in details],
            "exposure": exposure, "states": states, "details": details,
            "first": first_prices or 0}


# ------------------------------------------------------------------ figures
def _fig(w, h):
    plt.rcParams.update(STYLE)
    return plt.figure(figsize=(w, h), dpi=170)


def _clean(ax, axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if axis:
        ax.grid(True, axis=axis, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def _header(fig, title, subtitle, meta, x=0.065, y=0.955):
    fig.text(x, y, title, fontsize=17, fontweight="semibold", color=INK, ha="left", va="top")
    fig.text(x, y - 0.055, subtitle, fontsize=9.7, color=SECOND, ha="left", va="top")
    fig.text(0.985, y, meta, fontsize=8.2, color=MUTED, ha="right", va="top",
             family="DejaVu Sans Mono")


def fig_equity(result, days, closes, path):
    first = result["first"]
    x = list(range(first, len(days)))
    eq = [v / result["equity"][first] for v in result["equity"][first:]]
    bench = [closes[BENCH][i] / closes[BENCH][first] for i in x]
    peak, dd = eq[0], []
    for v in eq:
        peak = max(peak, v)
        dd.append(v / peak - 1)

    fig = _fig(12.6, 6.4)
    ax = fig.add_axes([0.07, 0.42, 0.90, 0.33])
    ax2 = fig.add_axes([0.07, 0.13, 0.90, 0.20], sharex=ax)
    plt.setp(ax.get_xticklabels(), visible=False)

    ax.plot(x, eq, color=BLUE, linewidth=1.4, label="dual momentum")
    ax.plot(x, bench, color=MUTED, linewidth=1.1, linestyle=(0, (4, 3)), label="CSI 300 buy and hold")
    ax.set_ylabel("growth of 1.00", fontsize=8.8)
    ax.legend(loc="upper left", frameon=False, fontsize=8.0)
    _clean(ax)

    ax2.fill_between(x, dd, 0, color=RED, alpha=0.16, linewidth=0)
    ax2.plot(x, dd, color=RED, linewidth=1.0)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_ylabel("drawdown", fontsize=8.8)
    _clean(ax2)
    ticks = [i for i in range(first, len(days), 120)]
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([days[i][:7] for i in ticks], fontsize=7.6, rotation=30, ha="right")

    _header(fig, "Dual momentum vs the benchmark",
            "the signal is recomputed monthly; the book is traded back to the target on the first session",
            "synthetic · 8 ETFs · 2019–2024")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_exposure(result, path):
    days = result["rebalance_days"]
    exp = [e * 100 for e in result["exposure"]]
    states = result["states"]
    fig = _fig(12.6, 4.8)
    ax = fig.add_axes([0.07, 0.16, 0.90, 0.60])
    shade = {"soft_risk_off": "#eda100", "medium_risk_off": "#eb6834",
             "hard_risk_off": "#d03b3b", "normal": None, "empty": None}
    for i, state in enumerate(states):
        if shade.get(state):
            ax.axvspan(i - 0.5, i + 0.5, color=shade[state], alpha=0.14, linewidth=0)
    ax.plot(range(len(exp)), exp, color=BLUE, linewidth=1.6)
    ax.fill_between(range(len(exp)), 0, exp, color=BLUE, alpha=0.08, linewidth=0)
    ax.set_ylim(0, 105)
    ax.set_xlim(0, len(exp) - 1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_ylabel("risky exposure target", fontsize=8.8)
    ticks = list(range(0, len(days), 12))
    ax.set_xticks(ticks)
    ax.set_xticklabels([days[i][:7] for i in ticks], fontsize=7.4, rotation=30, ha="right")
    _clean(ax)
    handles = [Patch(facecolor=BLUE, label="risky exposure"),
               Patch(facecolor=shade["soft_risk_off"], alpha=0.3, label="soft risk-off"),
               Patch(facecolor=shade["medium_risk_off"], alpha=0.3, label="medium risk-off"),
               Patch(facecolor=shade["hard_risk_off"], alpha=0.3, label="hard risk-off")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4,
              frameon=False, fontsize=7.8)

    _header(fig, "How much risk the model was willing to hold",
            "exposure = breadth (0.75–1.00) × vol target / estimated vol × canary scale (0.25–1.00)",
            f"synthetic · {len(exp)} monthly signals")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_allocation(result, days, path):
    first = result["first"]
    x = list(range(first, len(days)))
    codes = list(ASSETS)
    fig = _fig(12.6, 5.4)
    ax = fig.add_axes([0.07, 0.15, 0.90, 0.62])
    bottom = [0.0] * len(x)
    for code in codes:
        series = [result["weights"][i].get(code, 0.0) * 100 for i in x]
        ax.fill_between(x, bottom, [b + s for b, s in zip(bottom, series)],
                        color=COLORS[code], alpha=0.85, linewidth=0, label=NAMES[code])
        bottom = [b + s for b, s in zip(bottom, series)]
    cash = [max(0.0, 100 - b) for b in bottom]
    ax.fill_between(x, bottom, 100, color=SURFACE, linewidth=0)
    ax.set_ylim(0, 100)
    ax.set_xlim(first, len(days) - 1)
    ax.set_ylabel("weight, %", fontsize=8.8)
    ax.set_xticks([i for i in range(first, len(days), 120)])
    ax.set_xticklabels([days[i][:7] for i in range(first, len(days), 120)], fontsize=7.6)
    _clean(ax, None)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=4, frameon=False, fontsize=7.6)

    _header(fig, "What the book held, month to month",
            "three risky sleeves at most, the rest in bonds or money market (white is cash)",
            "synthetic · 2019–2024", y=0.975)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_scoreboard(result, path, pick=None):
    details = result["details"]
    if not details:
        return
    index = pick if pick is not None else len(details) // 2
    day, detail, targets, metrics = details[index]
    risky = [c for c, _ in DEFAULT_CONFIG.risky if c in metrics]
    rows = sorted(risky, key=lambda c: metrics[c].score, reverse=True)

    fig = _fig(10.6, 5.0)
    ax = fig.add_axes([0.20, 0.16, 0.76, 0.60])
    y = list(range(len(rows)))[::-1]
    values = [metrics[c].score for c in rows]
    colors = [ORANGE if c in detail["selected"] else
              (BLUE if metrics[c].pass_abs else BASELINE) for c in rows]
    ax.barh(y, values, height=0.58, color=colors, edgecolor="none")
    ax.axvline(0, color=MUTED, linewidth=0.9)
    for yi, c in zip(y, rows):
        tag = "selected" if c in detail["selected"] else ("passes" if metrics[c].pass_abs else "fails abs filter")
        ax.text(max(values) * 1.03 if metrics[c].score > 0 else 0.02, yi,
                f"  {NAMES[c]} · {tag}", va="center", fontsize=8.0, color=SECOND)
    ax.set_yticks([])
    ax.set_xlabel("score = weighted momentum / volatility", fontsize=8.8)
    ax.set_xlim(min(0, min(values)) * 1.15, max(values) * 1.65)
    _clean(ax, "x")
    ax.legend(handles=[Patch(facecolor=ORANGE, label="selected (top 3)"),
                       Patch(facecolor=BLUE, label="passes absolute filter"),
                       Patch(facecolor=BASELINE, label="fails")],
              loc="lower right", frameon=False, fontsize=7.8)

    _header(fig, f"Scoreboard on {day}",
            f"canary state: {detail['canary_state'].replace('_', ' ')} · risky exposure {detail['risky_exposure']:.0%}",
            "synthetic · six risky assets")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def fig_vol(result, days, path, target=0.12):
    first = result["first"]
    eq = result["equity"]
    rets = [0.0] + [eq[i] / eq[i - 1] - 1.0 if eq[i - 1] else 0.0 for i in range(1, len(eq))]
    roll = []
    for i in range(len(eq)):
        if i < 60:
            roll.append(None)
            continue
        window = rets[i - 59:i + 1]
        m = sum(window) / len(window)
        sd = math.sqrt(sum((r - m) ** 2 for r in window) / (len(window) - 1))
        roll.append(sd * math.sqrt(252) * 100)

    x = list(range(first, len(days)))
    fig = _fig(11.6, 4.6)
    ax = fig.add_axes([0.08, 0.16, 0.88, 0.60])
    ax.plot(x, [roll[i] for i in x], color=BLUE, linewidth=1.2)
    ax.axhline(target * 100, color=ORANGE, linewidth=1.1, linestyle=(0, (4, 3)))
    ax.text(len(days) - 2, target * 100 + 0.8, f"target {target:.0%}", ha="right",
            fontsize=8.0, color=SECOND)
    ax.set_ylabel("60-day realised vol, annualised", fontsize=8.8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_xticks([i for i in range(first, len(days), 120)])
    ax.set_xticklabels([days[i][:7] for i in range(first, len(days), 120)], fontsize=7.6)
    _clean(ax)

    _header(fig, "Did the volatility target hold?",
            "rolling 60-day realised volatility of the book against the 12% target; exposure is capped at 100%",
            "synthetic · 2019–2024")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)



# --------------------------------------------------------------------- main
def main() -> int:
    days, closes = build_market()
    result = run(days, closes)

    eq = result["equity"]
    first = result["first"]
    bench = closes[BENCH]
    rets = [eq[i] / eq[i - 1] - 1.0 for i in range(first + 1, len(eq))]
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
    peak, max_dd = eq[first], 0.0
    for v in eq[first:]:
        peak = max(peak, v)
        max_dd = min(max_dd, v / peak - 1.0)

    print("Multi-asset dual momentum — offline demo")
    print(f"  sessions        {len(days)}")
    print(f"  monthly signals {len(result['exposure'])}")
    print(f"  total return    {eq[-1] / eq[first] - 1:+.2%}"
          f"   (CSI 300 buy & hold {bench[-1] / bench[first] - 1:+.2%})")
    print(f"  annual return   {mean * 252:+.2%}")
    print(f"  annual vol      {math.sqrt(var) * math.sqrt(252):.2%}")
    print(f"  max drawdown    {max_dd:.2%}")
    states: dict[str, int] = {}
    for s in result["states"]:
        states[s] = states.get(s, 0) + 1
    print("  canary states   " + ", ".join(f"{k}={v}" for k, v in sorted(states.items())))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig_equity(result, days, closes, FIG_DIR / "equity.png")
    fig_exposure(result, FIG_DIR / "exposure.png")
    fig_allocation(result, days, FIG_DIR / "allocation.png")
    fig_scoreboard(result, FIG_DIR / "scoreboard.png")
    fig_vol(result, days, FIG_DIR / "vol_target.png")
    print(f"\n  five figures written to {FIG_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
