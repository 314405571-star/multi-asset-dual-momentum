# Multi-Asset Dual Momentum

**Pick the three strongest risky assets, size them to a 12% volatility target,
cut exposure when the market turns, and park the rest in bonds or cash —
rebalanced once a month.**

The signal has four layers, all computed from the trailing 260 daily closes:

| Layer | Rule |
|---|---|
| Score | `score = (0.40·ret21 + 0.30·ret63 + 0.20·ret126 + 0.10·ret252) / vol63` |
| Absolute filter | passes if `last > MA200` **and** `ret252 > 0` **and** `trend_quality > 0` |
| Canary | if the risky universe is broadly weak, scale exposure by 0.75 / 0.50 / 0.25 |
| Exposure | `breadth × min(1, 0.12 / est. portfolio vol) × canary`, capped at 100% |
| Defensive | the residual goes to a bond ETF if it passes the same filter, else money market |

`trend_quality` is the fit of a straight line to log price over 120 days:
annualised slope × R² — a steep trend that is also straight scores high.

[English](README.md) | [中文](README.zh-CN.md)

![Dual momentum vs benchmark](examples/figures/equity.png)

---

## The idea

**Dual momentum** = relative momentum (which assets are strongest) + absolute
momentum (is it a good time to be in risk at all). The six risky assets —
CSI 300, CSI 500, ChiNext, Nasdaq 100, S&P 500, Gold — are ranked by
volatility-adjusted momentum; only those above their 200-day average with a
positive one-year return and a clean trend are eligible. The top three get
inverse-volatility weights.

On top of that, three brakes reduce the size of the bet when the tape weakens:

- **breadth** — hold only 1 or 2 names and the sleeve is 75% / 90% instead of 100%;
- **volatility target** — if the basket's estimated 60-day volatility is above
  12%, the exposure is scaled down to bring it back;
- **canary** — if most risky assets are below their 60-day average and falling,
  exposure is multiplied by 0.25–0.75.

Whatever is not in risky assets sits in a Treasury bond ETF (if it passes the
same absolute filter and beats cash) or in a money-market ETF.

![Exposure over time](examples/figures/exposure.png)

![Allocation over time](examples/figures/allocation.png)

---

## Quick start

```bash
pip install -r requirements.txt

# Offline: 8 synthetic ETFs 2019–2024, monthly signal, five figures
python examples/demo_strategy.py
```

As a library — no pandas, no network:

```python
from src.dualmomentum import Config, build_portfolio, compute_metrics

metrics = {code: compute_metrics(code, closes[code]) for code in universe}
returns = {code: daily_returns[code] for code in universe}
targets, detail = build_portfolio(metrics, returns, Config())
detail["risky_exposure"], detail["canary_state"], detail["selected"]
```

The original implementation runs on [JoinQuant](https://www.joinquant.com/post/68803)
and is preserved verbatim in [`legacy/`](legacy/).

---

## What the demo shows

```
sessions        1565
monthly signals 60
total return    +39.56%   (CSI 300 buy & hold -36.94%)
annual return   +6.98%
annual vol      10.40%
max drawdown    -12.74%
canary states   hard_risk_off=3, medium_risk_off=1, normal=44, soft_risk_off=12
```

Across the synthetic 2022 drawdown the canary fired in hard, medium and soft
form, and the book's realised volatility stayed near the 12% target for most of
the sample.

![Scoreboard](examples/figures/scoreboard.png)

![Volatility target](examples/figures/vol_target.png)

---

## Repository layout

```
.
├── src/dualmomentum/model.py     # metrics, canary, exposure, portfolio (pure)
├── examples/demo_strategy.py     # synthetic market, five figures
├── examples/figures/
├── legacy/dual_momentum_v1.py    # the JoinQuant strategy, unmodified
├── docs/原理.md                    # the algorithm, in Chinese
├── docs/公众号文章.md               # the Chinese introduction article
└── requirements.txt
```

---

## Scope

- **No validation claim.** The demo market is synthetic; the figures show the
  mechanics, not the strategy's edge.
- **A monthly signal, not a trading system.** The JoinQuant original trades at
  14:45/14:50 on the first session of the month; the demo rebalances at the
  close of that session.
- **Costs are approximated** as a flat 0.065% per trade side (commission +
  slippage); no taxes, no premium/discount on ETFs.
- **Lookback is 260 sessions** — the first signal needs a full year of data.

---

## Data & disclaimer

For research and education only — **not investment advice**.

## License

MIT
