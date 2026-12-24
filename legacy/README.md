# Legacy: the original strategy, verbatim

`dual_momentum_v1.py` is the JoinQuant strategy "多资产双动量ETF策略（月调仓）"
by estivation (https://www.joinquant.com/post/68803), saved without a single
edit. It is the source this repo reproduces in pure Python.

The four layers live in these functions:

| Function | Layer |
|---|---|
| `_build_metrics` | momentum (`ret21..ret252`), `vol63`, `trend_quality`, `score`, `pass_abs` |
| `_compute_canary_scale` | the canary scale (0.25 / 0.50 / 0.75 / 1.00) |
| `_compute_risky_exposure` | breadth × vol-target scale × canary |
| `_build_defensive_targets` | bond if it passes and beats cash, else money market |
| `_build_portfolio` | ranks the top-3, inverse-vol weights, cap, normalisation |
| `rebalance` / `execute_rebalance_*` | 14:40 signal, 14:45 sells, 14:50 buys |

It runs on JoinQuant (`from jqdata import *`) and is kept as a reference for
the original thresholds and the intraday schedule.
