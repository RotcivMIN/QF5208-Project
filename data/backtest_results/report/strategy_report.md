# 量在价先 — Crypto Daily Coin Selection Strategy

## 1. Strategy Overview

> **Core Idea:** 每天从币池中，选出成交量正在异常放大、但价格还没跟上的币买入 — "量在价先"

| Parameter | Value |
|-----------|-------|
| Type | Pure Long, Daily Rebalance, Equal Weight |
| Universe | Binance USDT Spot, Top 100 by historical quote volume |
| Holdings | Top 5 coins by VolPriceDivergence |
| Fee Model | 0.3% per trade (0.1% commission + 0.2% slippage) |
| Period | 2022-01-01 to 2025-12-31 |

---

## 2. Performance Summary

| Metric | Full | In-Sample (2022-2023) | Out-of-Sample (2024-2025) |
|--------|------|----------------------|--------------------------|
| Total Return | **28.49%** | 9.53% | 16.06% |
| Annual Return | **6.47%** | 4.67% | 7.74% |
| Sharpe Ratio | **0.15** | 0.10 | 0.23 |
| Max Drawdown | **-49.11%** | -49.11% | -42.31% |
| Volatility (ann.) | 42.24% | — | — |
| Final Value | **$128,487** | — | — |

> **Overfitting Check:** OOS (7.74%/yr) > IS (4.67%/yr) ✓

---

## 3. Episode Analysis (Trade-by-Trade)

每两段空仓之间的连续交易视为一次"出手"（Episode）。

| Metric | Value |
|--------|-------|
| Total Episodes | **31** |
| Wins / Losses | **9W** / **22L** |
| Win Rate | **29.0%** |
| Avg Win | +22.94% |
| Avg Loss | -6.05% |
| Profit Factor | 1.55 |
| Avg Duration | 9.4 days |
| Avg Peak Gain (最大浮盈) | +13.36% |
| Avg Max Drawback (期内回撤) | -9.14% |
| Avg Gave Back (出场回吐) | -9.09% |
| Best Episode | #9 (2023-01-08, 47d, **+86.77%**) |
| Worst Episode | #8 (2022-11-07, 1d, **-31.60%**) |
| Worst Drawback | #8 (2022-11-07, peak +0.0%, dd **-31.6%**) |
| Cash Ratio | 1170/1461 days (**80.1%** in cash) |

### Episode Detail

| # | Entry | Exit | Days | PnL(%) | PnL($) | Peak Gain(%) | Max Drawback(%) | Gave Back(%) |
|---|-------|------|------|--------|--------|--------------|-----------------|--------------|
| 🔴 1 | 2022-02-10 | 2022-02-17 | 7 | -4.27 | $-4,266 | +6.1 | -9.8 | -9.8 |
| 🔴 2 | 2022-03-18 | 2022-03-20 | 2 | -4.97 | $-4,759 | +0.0 | -5.0 | -5.0 |
| 🔴 3 | 2022-03-22 | 2022-03-23 | 1 | -0.04 | $-34 | +0.0 | -0.3 | -0.0 |
| 🟢 4 | 2022-03-25 | 2022-04-06 | 12 | +6.03 | $+5,481 | +31.1 | -19.1 | -19.1 |
| 🔴 5 | 2022-07-18 | 2022-08-18 | 31 | -8.01 | $-7,722 | +8.9 | -15.5 | -15.5 |
| 🟢 6 | 2022-10-28 | 2022-10-31 | 3 | +7.67 | $+6,802 | +13.6 | -5.2 | -5.2 |
| 🔴 7 | 2022-11-01 | 2022-11-06 | 5 | -6.82 | $-6,515 | +3.0 | -9.5 | -9.5 |
| 🔴 8 | 2022-11-07 | 2022-11-08 | 1 | -31.60 | $-28,122 | +0.0 | -31.6 | -31.6 |
| 🟢 9 | 2023-01-08 | 2023-02-24 | 47 | +86.77 | $+52,811 | +116.3 | -13.8 | -13.7 |
| 🔴 10 | 2023-02-26 | 2023-02-27 | 1 | -3.26 | $-3,701 | +0.0 | -3.3 | -3.3 |
| 🔴 11 | 2023-05-28 | 2023-05-30 | 2 | -1.48 | $-1,623 | +0.0 | -1.5 | -1.5 |
| 🔴 12 | 2023-06-30 | 2023-07-12 | 12 | -8.51 | $-9,224 | +3.8 | -11.8 | -11.8 |
| 🔴 13 | 2023-07-13 | 2023-07-14 | 1 | -4.86 | $-4,821 | +0.0 | -4.9 | -4.9 |
| 🔴 14 | 2023-09-20 | 2023-09-24 | 4 | -3.74 | $-3,527 | +0.0 | -3.7 | -3.7 |
| 🔴 15 | 2023-09-28 | 2023-10-05 | 7 | -6.80 | $-6,177 | +2.9 | -9.4 | -9.4 |
| 🔴 16 | 2023-10-07 | 2023-10-09 | 2 | -5.97 | $-5,054 | +0.0 | -6.0 | -6.0 |
| 🟢 17 | 2023-11-30 | 2024-01-03 | 34 | +32.07 | $+25,513 | +47.8 | -11.1 | -10.6 |
| 🔴 18 | 2024-01-04 | 2024-01-05 | 1 | -3.80 | $-3,993 | +0.0 | -3.8 | -3.8 |
| 🟢 19 | 2024-02-09 | 2024-02-10 | 1 | +11.71 | $+11,832 | +11.7 | -0.3 | 0.0 |
| 🟢 20 | 2024-02-13 | 2024-03-19 | 35 | +45.46 | $+51,320 | +79.8 | -19.1 | -19.1 |
| 🔴 21 | 2024-05-20 | 2024-06-07 | 18 | -8.66 | $-14,226 | +0.0 | -8.7 | -8.7 |
| 🟢 22 | 2024-07-16 | 2024-07-17 | 1 | +0.70 | $+1,046 | +0.7 | -0.3 | 0.0 |
| 🔴 23 | 2024-07-19 | 2024-07-22 | 3 | -3.14 | $-4,743 | +2.2 | -5.2 | -5.2 |
| 🔴 24 | 2024-07-23 | 2024-07-25 | 2 | -6.65 | $-9,731 | +0.0 | -6.7 | -6.7 |
| 🔴 25 | 2024-08-23 | 2024-08-25 | 2 | -5.33 | $-7,281 | +0.8 | -6.1 | -6.1 |
| 🔴 26 | 2024-09-19 | 2024-10-02 | 13 | -0.88 | $-1,133 | +18.5 | -16.3 | -16.3 |
| 🔴 27 | 2024-11-28 | 2024-12-09 | 11 | -1.69 | $-2,168 | +19.5 | -17.8 | -17.8 |
| 🟢 28 | 2025-04-22 | 2025-04-29 | 7 | +1.25 | $+1,573 | +9.7 | -7.7 | -7.7 |
| 🔴 29 | 2025-05-02 | 2025-05-03 | 1 | -7.91 | $-10,092 | +0.0 | -7.9 | -7.9 |
| 🟢 30 | 2025-07-09 | 2025-07-31 | 22 | +14.83 | $+17,418 | +35.7 | -15.4 | -15.4 |
| 🔴 31 | 2025-09-20 | 2025-09-22 | 2 | -4.74 | $-6,396 | +1.9 | -6.5 | -6.5 |

---

## 4. Factor Design

| # | Factor | Type | Formula | Source |
|---|--------|------|---------|--------|
| ① | **VolSurge** | 量 | vol\_MA5 / vol\_MA20 | QuoteVolumeMean.py |
| ② | **Momentum** | 价 | close.pct\_change(20) | PctChange.py |
| ③ | **VolPriceDiv** | 量价 | VolSurge / (1+\|Mom\|) | Combined signal |

### Filters & Gates

| Layer | Gate | Rule | Source |
|-------|------|------|--------|
| Static | Stablecoin/Leveraged | exclusion | position-mgmt config.py |
| Static | min\_kline | ≥168 bars | position-mgmt config.py |
| ④ | ZfStd | pct:<0.8 | 超混合 filter\_list |
| ⑤ | ZfMeanQ | val:>0.5 | 超混合 filter\_list\_post |
| ⑥ | VolumeMeanQ | val:>0.5 | 超混合 filter\_list\_post |
| L0 | Equity DD | 60-day rolling >15% | MovingAverage.py |
| L1 | BTC Multi-MA | MA(20,30,40,50) <50% | MovingAverage.py |
| L2 | Breadth | >50% negative momentum | 超混合 val pattern |
| L3 | Quality | avg selected mom <0 | MovingAverage.py |

### Factor Statistics (Selected Coins)

| Factor | Mean | Std | Min | Max |
|--------|------|-----|-----|-----|
| vol_surge | 1.5243 | 0.3811 | 0.5592 | 2.8680 |
| momentum | 0.2075 | 0.1699 | -0.3373 | 1.0070 |
| vol_price_div | 1.2586 | 0.2949 | 0.4595 | 2.5021 |
| zfstd | 0.0829 | 0.0235 | 0.0249 | 0.1697 |
| zfmeanq | 0.8496 | 0.1599 | 0.5500 | 1.0000 |
| vol_mean_q | 0.9308 | 0.1189 | 0.5500 | 1.0000 |

---

## 5. Top Selected Coins

| Coin | Days | Freq(%) |
|------|------|---------|
| NEO-USDT | 45 | 15.5% |
| EOS-USDT | 44 | 15.1% |
| BNB-USDT | 41 | 14.1% |
| RSR-USDT | 35 | 12.0% |
| THETA-USDT | 35 | 12.0% |
| GRT-USDT | 35 | 12.0% |
| MINA-USDT | 35 | 12.0% |
| MKR-USDT | 33 | 11.3% |
| ROSE-USDT | 32 | 11.0% |
| XRP-USDT | 31 | 10.7% |
| BNX-USDT | 31 | 10.7% |
| DOGE-USDT | 30 | 10.3% |
| MASK-USDT | 29 | 10.0% |
| ENS-USDT | 28 | 9.6% |
| BAKE-USDT | 27 | 9.3% |

---

## 6. Decision Flow

```
每天开盘:
  L0: 近60天亏超15%？           → 清仓等待 (自动恢复)
  L1: BTC Multi-MA conf < 50%？ → 清仓
  L2: 池中>50%币20日涨幅为负？   → 清仓
  
  → 计算因子 → 过滤 (ZfStd/ZfMeanQ/VolMeanQ)
  → 按 VolPriceDivergence 排名 → Top 5
  
  L3: 选出的5个币平均momentum<0？→ 不买
  
  → 等权 × BTC_confidence 买入
```

---

## 7. Charts

![Equity & Drawdown](1_equity_drawdown.png)
![Episode Timeline](6_episode_timeline.png)

---

*⚠️ Extreme events (FTX collapse etc.) require manual intervention. All filters traceable to source projects.*
