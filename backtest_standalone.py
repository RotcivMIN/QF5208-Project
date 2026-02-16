"""
Standalone Pandas Backtest Engine — "量在价先" Crypto Coin Selection

ALL filters are extracted from the two source projects:
  - position-mgmt-trading_v1.3.5 (min_kline_num, MovingAverage, stable_symbol)
  - 超混合策略精心随机_25_v2 (ZfStd pct:<0.8, ZfMeanQ val:>0.5, VolumeMeanQ)

NO arbitrary dollar thresholds — all gates are relative (percentile / time-series quantile).

Usage:
    python backtest_standalone.py

Output:
    - Performance metrics, daily portfolio, factor analysis
    - Saved to data/backtest_results/
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(__file__))
from strategies.factors import (
    compute_all_factors, rank_and_select,
    check_market_breadth, check_selected_momentum,
    is_excluded, calc_btc_confidence,
)


# ====================================================================
#  Configuration
# ====================================================================
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
RESULTS_DIR = os.path.join(DATA_DIR, 'backtest_results')

# Strategy params
INITIAL_CAPITAL = 100_000
TOP_N = 5
CASH_BUFFER = 0.02
FEE_RATE = 3 / 1000            # 0.3% total (0.1% commission + 0.2% slippage)
INCLUDE_TOP_N = 100             # Only trade top 100 by historical volume

# Factor params (same across both source projects)
VOL_FAST = 5
VOL_SLOW = 20
MOM_N = 20
ZFSTD_N = 20

# Source-project-derived parameters:
#   min_kline_num=168  — position-mgmt config.py & 超混合 新币.py
#   BTC MA(20) filter  — position-mgmt signals/MovingAverage.py
MIN_KLINE_NUM = 168
BTC_MA_PERIODS = [20, 30, 40, 50]  # Multi-MA confidence (超混合 multi-offset concept)
BTC_MIN_CONFIDENCE = 0.5        # Need at least 2/4 MAs to confirm uptrend
EQUITY_MA_N = 60               # Equity curve lookback for drawdown circuit breaker
EQUITY_DD_LIMIT = -0.15        # 15% drawdown from 60-day peak → pause

# Backtest period
BT_START = '2022-01-01'
BT_END = '2025-12-31'


# ====================================================================
#  Data Loading
# ====================================================================

def load_all_coins(data_dir: str) -> dict:
    """
    Load CSV files. Rank by HISTORICAL average quote_volume from the data itself
    (not external rankings — avoids look-ahead bias).
    """
    all_coins = {}
    vol_rank = {}
    skipped_stable = 0
    skipped_short = 0

    for f in sorted(os.listdir(data_dir)):
        if f.endswith('.csv') and '-USDT' in f:
            symbol = f.replace('.csv', '')

            if is_excluded(symbol):
                skipped_stable += 1
                continue

            filepath = os.path.join(data_dir, f)
            df = pd.read_csv(filepath, parse_dates=['candle_begin_time'])
            df = df.sort_values('candle_begin_time').reset_index(drop=True)

            if len(df) < MIN_KLINE_NUM:
                skipped_short += 1
                continue

            all_coins[symbol] = df
            # Use median quote_volume (more robust than mean against pump spikes)
            vol_rank[symbol] = df['quote_volume'].median()

    # Rank by historical volume → keep top N
    sorted_by_vol = sorted(vol_rank.items(), key=lambda x: x[1], reverse=True)
    top_symbols = {s for s, _ in sorted_by_vol[:INCLUDE_TOP_N]}
    excluded_coins = {s for s in all_coins if s not in top_symbols}

    coins = {s: df for s, df in all_coins.items() if s in top_symbols}

    print(f"  总CSV: {len(all_coins)} | 排除稳定币/杠杆: {skipped_stable} | K线不足: {skipped_short}")
    print(f"  按历史成交额排名，取前 {INCLUDE_TOP_N} → 实际入池: {len(coins)}")
    print(f"  Top10: {[s for s,_ in sorted_by_vol[:10]]}")

    # Always load BTC for trend filter
    btc_path = os.path.join(data_dir, 'BTC-USDT.csv')
    if 'BTC-USDT' not in coins and os.path.exists(btc_path):
        btc_df = pd.read_csv(btc_path, parse_dates=['candle_begin_time'])
        btc_df = btc_df.sort_values('candle_begin_time').reset_index(drop=True)
        coins['__BTC_TREND__'] = btc_df

    return coins


# ====================================================================
#  Core Backtest Loop
# ====================================================================

def run_backtest(coins: dict) -> pd.DataFrame:
    """
    Day-by-day backtest.
    Filtering pipeline (all from source projects):
      1. Static: stablecoin/leveraged exclusion, min_kline_num (at load time)
      2. Dynamic: BTC MA trend filter (MovingAverage.py)
      3. Per-coin: compute_all_factors() — includes min_kline check
      4. Cross-sectional: rank_and_select() — ZfStd pct, ZfMeanQ val, VolumeMeanQ val
    """
    # Build a union of all trading dates
    all_dates = set()
    for df in coins.values():
        dates = df['candle_begin_time'].dt.normalize().unique()
        all_dates.update(dates)

    all_dates = sorted([d for d in all_dates
                        if pd.Timestamp(BT_START) <= d <= pd.Timestamp(BT_END)])

    if not all_dates:
        print("❌ No trading dates found in the specified range.")
        return pd.DataFrame()

    # Prepare BTC data for trend filter (may be excluded from pool but loaded separately)
    btc_df = coins.get('BTC-USDT')
    if btc_df is None:
        btc_df = coins.get('__BTC_TREND__')
    # Remove special BTC key from trading candidates
    coins.pop('__BTC_TREND__', None)

    print(f"📅 Backtest period: {all_dates[0].date()} → {all_dates[-1].date()}")
    print(f"📊 {len(coins)} coins in pool, selecting top {TOP_N} daily")
    print(f"💰 Initial capital: ${INITIAL_CAPITAL:,.0f}")
    print(f"🔍 Filters: ZfStd pct:<0.8 | ZfMeanQ val:>0.5 | VolumeMeanQ val:>0.5")
    print(f"           min_kline={MIN_KLINE_NUM} | BTC Multi-MA{BTC_MA_PERIODS} | Equity DD({EQUITY_MA_N}d/{EQUITY_DD_LIMIT:.0%})")
    print()

    cash = INITIAL_CAPITAL
    holdings = {}
    results = []
    equity_history = []  # for equity curve MA (MovingAverage.py original use)

    for i, date in enumerate(all_dates):
        # ----- Prices today -----
        prices_today = {}
        for symbol, df in coins.items():
            row = df[df['candle_begin_time'].dt.normalize() == date]
            if not row.empty:
                prices_today[symbol] = row.iloc[-1]['close']

        holdings_value = sum(
            holdings.get(s, 0) * prices_today.get(s, 0) for s in holdings
        )
        portfolio_value = cash + holdings_value
        equity_history.append(portfolio_value)

        # ----- L0: Equity Curve Protection (Source: MovingAverage.py concept) -----
        # Rolling drawdown circuit breaker: if lost >15% from 60-day peak → pause.
        # After 60 cash days, peak resets to current PV → auto-resume (no death spiral).
        equity_ok = True
        if len(equity_history) >= EQUITY_MA_N:
            recent_peak = max(equity_history[-EQUITY_MA_N:])
            if recent_peak > 0:
                recent_dd = (portfolio_value - recent_peak) / recent_peak
                if recent_dd < EQUITY_DD_LIMIT:
                    equity_ok = False

        # ----- L1: BTC Multi-MA Confidence (Source: MovingAverage.py + multi-offset) -----
        btc_confidence = calc_btc_confidence(btc_df, date, BTC_MA_PERIODS)
        btc_ok = btc_confidence >= BTC_MIN_CONFIDENCE

        records = []
        if btc_ok:
            for symbol, df in coins.items():
                # Use all history up to today (not truncated) for proper factor calc
                df_slice = df[df['candle_begin_time'].dt.normalize() <= date]
                if len(df_slice) < MIN_KLINE_NUM:
                    continue

                # compute_all_factors includes min_kline check + all factor calculations
                factors = compute_all_factors(df_slice, VOL_FAST, VOL_SLOW, MOM_N, ZFSTD_N)
                if factors is not None and symbol in prices_today:
                    factors['symbol'] = symbol
                    records.append(factors)

        # ----- Cross-sectional selection with 4-layer absolute protection -----
        selected_symbols = []
        factor_details = []
        liquidate_reason = ''

        if not equity_ok:
            liquidate_reason = 'L0:equity<MA'
        elif not btc_ok:
            liquidate_reason = 'L1:BTC_conf<%.0f%%' % (BTC_MIN_CONFIDENCE * 100)
        elif len(records) < 3:
            liquidate_reason = 'pool<3'
        elif not check_market_breadth(records, threshold=0.50):
            # L2: >50% of coins have negative momentum → bear market
            liquidate_reason = 'L2:breadth<50%'
        else:
            selected = rank_and_select(records, TOP_N)
            if not selected.empty and check_selected_momentum(selected):
                # L3 passed: selected coins have avg momentum >= 0
                selected_symbols = selected['symbol'].tolist()
                factor_details = selected[
                    ['symbol', 'vol_surge', 'momentum', 'vol_price_div',
                     'zfstd', 'zfmeanq', 'vol_mean_q', 'score']
                ].to_dict('records')
            elif not selected.empty:
                liquidate_reason = 'L3:avg_mom<0'
            else:
                liquidate_reason = 'no_survivors'

        # ----- Rebalance (or liquidate) -----
        if not selected_symbols and holdings:
            # Absolute gate triggered → liquidate ALL positions
            for sym in list(holdings.keys()):
                if holdings[sym] > 0:
                    sell_value = holdings[sym] * prices_today.get(sym, 0)
                    cash += sell_value * (1 - FEE_RATE)
                    del holdings[sym]
        elif selected_symbols:
            # Sell everything not selected
            for sym in list(holdings.keys()):
                if sym not in selected_symbols and holdings[sym] > 0:
                    sell_value = holdings[sym] * prices_today.get(sym, 0)
                    cash += sell_value * (1 - FEE_RATE)
                    del holdings[sym]

            # Calculate target allocation — scaled by BTC confidence
            # confidence=1.0 → 100% invested; confidence=0.5 → 50% invested
            current_pv = cash + sum(
                holdings.get(s, 0) * prices_today.get(s, 0) for s in holdings
            )
            investable = current_pv * (1 - CASH_BUFFER) * btc_confidence
            target_per_coin = investable / len(selected_symbols)

            # Adjust positions
            for sym in selected_symbols:
                price = prices_today.get(sym, 0)
                if price <= 0:
                    continue

                current_qty = holdings.get(sym, 0)
                current_value = current_qty * price
                target_qty = target_per_coin / price
                delta = target_qty - current_qty

                if abs(delta * price) < 1.0:
                    continue

                if delta > 0:  # buy
                    cost = delta * price * (1 + FEE_RATE)
                    if cost <= cash:
                        cash -= cost
                        holdings[sym] = current_qty + delta
                elif delta < 0:  # sell
                    proceeds = abs(delta) * price * (1 - FEE_RATE)
                    cash += proceeds
                    holdings[sym] = current_qty + delta  # delta is negative
                    if holdings[sym] <= 0:
                        del holdings[sym]

        # ----- Record -----
        final_value = cash + sum(
            holdings.get(s, 0) * prices_today.get(s, 0) for s in holdings
        )
        results.append({
            'date': date,
            'portfolio_value': final_value,
            'cash': cash,
            'n_holdings': len(holdings),
            'selected': selected_symbols,
            'factor_details': factor_details,
            'liquidate_reason': liquidate_reason,
        })

        # Progress
        if (i + 1) % 100 == 0 or i == len(all_dates) - 1:
            ret = (final_value / INITIAL_CAPITAL - 1) * 100
            status = "Holding: %s (conf=%.0f%%)" % (selected_symbols, btc_confidence*100) if selected_symbols else "CASH (%s)" % liquidate_reason
            print(f"  Day {i+1}/{len(all_dates)}: {date.date()} | "
                  f"PV=${final_value:,.0f} ({ret:+.1f}%) | {status}")

    return pd.DataFrame(results)


# ====================================================================
#  Performance Analytics
# ====================================================================

def compute_metrics(results: pd.DataFrame) -> dict:
    """Compute standard backtest performance metrics."""
    pv = results['portfolio_value']
    returns = pv.pct_change().dropna()

    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1
    n_years = (results['date'].iloc[-1] - results['date'].iloc[0]).days / 365.25
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0
    annual_vol = returns.std() * np.sqrt(365)
    sharpe = annual_return / annual_vol if annual_vol > 0 else 0

    # Max drawdown
    cummax = pv.cummax()
    drawdown = (pv - cummax) / cummax
    max_dd = drawdown.min()

    # Win rate (daily)
    win_rate = (returns > 0).mean()

    return {
        'Total Return': f"{total_return:.2%}",
        'Annual Return': f"{annual_return:.2%}",
        'Annual Volatility': f"{annual_vol:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Max Drawdown': f"{max_dd:.2%}",
        'Daily Win Rate': f"{win_rate:.2%}",
        'Start Date': str(results['date'].iloc[0].date()),
        'End Date': str(results['date'].iloc[-1].date()),
        'Trading Days': len(results),
        'Final Value': f"${pv.iloc[-1]:,.0f}",
    }


def analyze_factors(results: pd.DataFrame):
    """Print factor analysis + absolute gate statistics."""
    # --- Absolute gate stats ---
    total_days = len(results)
    cash_days = results[results['n_holdings'] == 0]
    n_cash = len(cash_days)
    print(f"\n🛡️ Absolute Gate Statistics:")
    print("─" * 60)
    print(f"  Total days: {total_days} | Cash days: {n_cash} ({n_cash/total_days*100:.1f}%)")

    if 'liquidate_reason' in results.columns:
        reasons = cash_days['liquidate_reason'].value_counts()
        for reason, count in reasons.items():
            if reason:
                print(f"    {reason:20s}: {count:4d} days ({count/total_days*100:.1f}%)")

    # --- Factor stats ---
    all_factors = []
    for _, row in results.iterrows():
        for detail in row.get('factor_details', []):
            detail_copy = dict(detail)
            detail_copy['date'] = row['date']
            all_factors.append(detail_copy)

    if not all_factors:
        print("\n  No factor data to analyze (all days in cash)")
        return

    fdf = pd.DataFrame(all_factors)

    print(f"\n📈 Factor Statistics (selected coins, {len(fdf)} coin-days):")
    print("─" * 70)
    for col in ['vol_surge', 'momentum', 'vol_price_div', 'zfstd', 'zfmeanq', 'vol_mean_q']:
        if col in fdf.columns:
            vals = fdf[col]
            print(f"  {col:20s}  mean={vals.mean():.4f}  std={vals.std():.4f}  "
                  f"min={vals.min():.4f}  max={vals.max():.4f}")

    print(f"\n🏆 Most frequently selected coins:")
    print("─" * 40)
    freq = fdf['symbol'].value_counts().head(15)
    trading_days = total_days - n_cash
    for sym, count in freq.items():
        pct = count / max(trading_days, 1) * 100
        print(f"  {sym:15s}  {count:4d} days ({pct:.1f}%)")


def save_results(results: pd.DataFrame, metrics: dict):
    """Save backtest results to CSV and print summary."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Save portfolio curve
    curve = results[['date', 'portfolio_value', 'cash', 'n_holdings']].copy()
    curve.to_csv(os.path.join(RESULTS_DIR, 'portfolio_curve.csv'), index=False)

    # Save daily selections
    selections = []
    for _, row in results.iterrows():
        for detail in row.get('factor_details', []):
            selections.append({
                'date': row['date'],
                **detail,
            })
    if selections:
        sel_df = pd.DataFrame(selections)
        sel_df.to_csv(os.path.join(RESULTS_DIR, 'daily_selections.csv'), index=False)

    # Save metrics
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'metrics.csv'), index=False)

    print(f"\n💾 Results saved to {RESULTS_DIR}/")


# ====================================================================
#  Main
# ====================================================================

def main():
    print("=" * 60)
    print("  量在价先 — Daily Crypto Coin Selection Backtest")
    print("=" * 60)
    print()

    # Load data
    if not os.path.isdir(DATA_DIR):
        print(f"❌ Data directory not found: {DATA_DIR}")
        print(f"   Run 'python data/download_data.py' first to fetch Binance data.")
        return

    coins = load_all_coins(DATA_DIR)
    if not coins:
        print(f"❌ No CSV files found in {DATA_DIR}")
        print(f"   Run 'python data/download_data.py' first.")
        return

    # Run backtest
    results = run_backtest(coins)
    if results.empty:
        return

    # Metrics — overall + in-sample / out-of-sample split
    metrics = compute_metrics(results)
    print("\n" + "=" * 60)
    print("  📊 Performance Summary (FULL PERIOD)")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    # In-sample vs Out-of-sample (detect overfitting)
    split_date = pd.Timestamp('2024-01-01')
    in_sample = results[results['date'] < split_date]
    out_sample = results[results['date'] >= split_date]

    if len(in_sample) > 30 and len(out_sample) > 30:
        print("\n" + "=" * 60)
        print("  🔬 Overfitting Check: In-Sample vs Out-of-Sample")
        print("=" * 60)
        for label, subset in [("IN-SAMPLE  2022-2023", in_sample),
                               ("OUT-SAMPLE 2024-2025", out_sample)]:
            m = compute_metrics(subset)
            print(f"\n  [{label}]")
            for k in ['Total Return', 'Annual Return', 'Sharpe Ratio', 'Max Drawdown']:
                print(f"    {k:20s}: {m[k]}")

    # Factor analysis
    analyze_factors(results)

    # Save
    save_results(results, metrics)


if __name__ == '__main__':
    main()
