# 多资产双动量 ETF 策略

**挑出动量最强的三只风险资产，按 12% 的波动率目标定仓位，市场转弱时自动降杠杆，
剩下的钱放进国债或货币 ETF——每月调仓一次。**

信号分四层，全部由过去 260 个交易日的收盘价算出：

| 层 | 规则 |
|---|---|
| 打分 | `score = (0.40·ret21 + 0.30·ret63 + 0.20·ret126 + 0.10·ret252) / vol63` |
| 绝对过滤 | `latest > MA200` **且** `ret252 > 0` **且** `trend_quality > 0` 才算通过 |
| 金丝雀 | 风险资产整体走弱时，敞口乘 0.75 / 0.50 / 0.25 |
| 敞口 | `广度系数 × min(1, 0.12 / 组合预估波动) × 金丝雀系数`，上限 100% |
| 防御仓 | 剩余仓位：国债 ETF 通过同一过滤且跑赢货币则买国债，否则货币 ETF |

`trend_quality` 是 120 日对数价格对一条直线的拟合：年化斜率 × R²——
既要涨得陡，也要涨得直。

[English](README.md) | [中文](README.zh-CN.md)

![双动量 vs 基准](examples/figures/equity.png)

---

## 思路

**双动量** = 相对动量（哪些资产最强） + 绝对动量（现在该不该碰风险资产）。
六只风险资产——沪深300、中证500、创业板、纳指100、标普500、黄金——
按"波动率调整后的动量"排序；只有站上 200 日线、近一年收益为正、趋势够直的才有资格入选，
前 3 名按波动率倒数分配权重。

在此之上还有三道"刹车"：

- **广度系数**：只选出 1 只或 2 只时，风险仓位只给 75% / 90%；
- **波动率目标**：组合预估年化波动超过 12%，就按比例缩小敞口；
- **金丝雀**：多数风险资产跌破 60 日线且在下跌时，敞口再乘 0.25–0.75。

没投出去的钱放在国债 ETF（同样要过绝对过滤且跑赢货币基金）或货币 ETF 里。

![敞口随时间变化](examples/figures/exposure.png)

![持仓结构随时间变化](examples/figures/allocation.png)

---

## 快速开始

```bash
pip install -r requirements.txt

# 离线：8 只合成 ETF，2019–2024，月度信号，五张图
python examples/demo_strategy.py
```

当成纯库用——不需要 pandas，也不需要网络：

```python
from src.dualmomentum import Config, build_portfolio, compute_metrics

metrics = {code: compute_metrics(code, closes[code]) for code in universe}
returns = {code: daily_returns[code] for code in universe}
targets, detail = build_portfolio(metrics, returns, Config())
detail["risky_exposure"], detail["canary_state"], detail["selected"]
```

原版运行在[聚宽](https://www.joinquant.com/post/68803)上，代码逐字保留在 [`legacy/`](legacy/)。

---

## 离线 demo 的输出

```
sessions        1565
monthly signals 60
total return    +39.56%   (CSI 300 buy & hold -36.94%)
annual return   +6.98%
annual vol      10.40%
max drawdown    -12.74%
canary states   hard_risk_off=3, medium_risk_off=1, normal=44, soft_risk_off=12
```

在合成行情 2022 年的下跌段里，金丝雀的硬/中/软三档都触发过；
组合已实现波动率在大部分时间里贴着 12% 的目标走。

![单月打分](examples/figures/scoreboard.png)

![波动率目标](examples/figures/vol_target.png)

---

## 目录结构

```
.
├── src/dualmomentum/model.py     # 指标、金丝雀、敞口、组合构造（纯函数）
├── examples/demo_strategy.py     # 合成市场，五张图
├── examples/figures/
├── legacy/dual_momentum_v1.py    # 聚宽原版策略，未改动
├── docs/原理.md                    # 算法原理（中文）
├── docs/公众号文章.md               # 中文介绍文章
└── requirements.txt
```

---

## 范围说明

- **不做有效性背书。** demo 的市场是合成的；图展示的是机制，不是策略的优势。
- **这是月度信号，不是交易系统。** 聚宽原版在每月第一个交易日 14:45/14:50 下单；
  demo 在该日收盘再平衡。
- **成本是近似**：每边 0.065%（佣金 + 滑点）；没有税费、没有 ETF 折溢价。
- **回看 260 个交易日**——第一次信号需要一整年的数据。

---

## 数据与声明

仅供研究与学习，**不构成投资建议**。

## 许可证

MIT
