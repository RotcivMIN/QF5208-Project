"""
Factor Library — 量价背离选币策略

All factors AND filters are extracted from the two source projects:
  - position-mgmt-trading_v1.3.5
  - 超混合策略精心随机_25_v2

Selection factors (3):
  ① VolSurge      (量)   — QuoteVolumeMean.py concept
  ② Momentum      (价)   — PctChange.py
  ③ VolPriceDiv   (量价) — combined signal

Filter factors (4, all from source projects):
  ④ ZfStd         pct:<0.8   — 超混合 filter_list ('ZfStd', n, 'pct:<0.8')
  ⑤ ZfMeanQ       val:>0.5   — 超混合 filter_list_post ('ZfMeanQ', n, 'val:>0.5')
  ⑥ VolumeMeanQ   val:<0.5   — 超混合 filter_list_post ('VolumeMeanQ', n, 'val:<0.5')
  ⑦ min_kline_num = 168      — position-mgmt config.py

BTC trend filter:
  ⑧ MovingAverage — position-mgmt signals/MovingAverage.py
     equity > MA(n) → hold; equity < MA(n) → cash
"""

import numpy as np
import pandas as pd


# ====================================================================
#  Selection Factors (computed per coin, used for scoring)
# ====================================================================

def calc_vol_surge(df: pd.DataFrame, fast: int = 5, slow: int = 20) -> float:
    """
    ① Volume Surge (量因子)
    Source: Adapted from 超混合策略 QuoteVolumeMean.py
    """
    vol = df['volume']
    ma_fast = vol.rolling(fast, min_periods=1).mean()
    ma_slow = vol.rolling(slow, min_periods=1).mean()
    ratio = ma_fast / ma_slow
    return ratio.iloc[-1]


def calc_momentum(df: pd.DataFrame, n: int = 20) -> float:
    """
    ② Momentum (价因子)
    Source: position-mgmt-trading PctChange.py — close.pct_change(n)
    """
    return df['close'].pct_change(n).iloc[-1]


def calc_vol_price_divergence(df: pd.DataFrame,
                               vol_fast: int = 5,
                               vol_slow: int = 20,
                               mom_n: int = 20) -> float:
    """
    ③ Volume-Price Divergence (量价组合因子)
    VolSurge / (1 + |Momentum|)
    Core factor — "量在价先"
    """
    vol_surge = calc_vol_surge(df, vol_fast, vol_slow)
    momentum = calc_momentum(df, mom_n)
    if np.isnan(vol_surge) or np.isnan(momentum):
        return np.nan
    return vol_surge / (1 + abs(momentum))


# ====================================================================
#  Filter Factors (computed per coin, used as hard gates)
#  ALL extracted directly from source project filter_list configs
# ====================================================================

def calc_zfstd(df: pd.DataFrame, n: int = 20) -> float:
    """
    ④ ZfStd — Signed Amplitude Volatility
    Source: 超混合策略 ZfStd.py
    Used as: filter_list ('ZfStd', n, 'pct:<0.8')
    """
    mtm = df['close'].pct_change()
    zf = (df['high'] - df['low']) / df['open']
    signed_zf = np.where(mtm > 0, zf, -zf)
    signed_zf = pd.Series(signed_zf, index=df.index)
    return signed_zf.rolling(n, min_periods=1).std().iloc[-1]


def calc_zfmeanq(df: pd.DataFrame, n: int = 20) -> float:
    """
    ⑤ ZfMeanQ — Amplitude Mean Quantile (时序百分位)
    Source: 超混合策略 ZfMeanQ.py
    Used as: filter_list_post ('ZfMeanQ', n, 'val:>0.5')
    Meaning: val > 0.5 → recent volatility above historical median → coin is alive
             val < 0.5 → dead water, no activity
    """
    zf = (df['high'] - df['low']) / df['open']
    zf_mean = zf.rolling(n, min_periods=1).mean()
    return zf_mean.rolling(n, min_periods=1).rank(ascending=True, pct=True).iloc[-1]


def calc_volume_mean_q(df: pd.DataFrame, n: int = 20) -> float:
    """
    ⑥ VolumeMeanQ — Volume Mean Quantile (时序百分位)
    Source: 超混合策略 VolumeMeanQ.py
    Used as: filter_list_post ('VolumeMeanQ', n, 'val:<0.5')
    Meaning: val < 0.5 → recent volume below its own historical median
             We KEEP coins where volume is NOT at historical low
             (inverted for long: we want val >= 0.5 → volume is active)
    """
    v_mean = df['volume'].rolling(n, min_periods=1).mean()
    return v_mean.rolling(n, min_periods=1).rank(ascending=True, pct=True).iloc[-1]


def check_min_kline(df: pd.DataFrame, min_kline_num: int = 168) -> bool:
    """
    ⑦ Minimum K-line count
    Source: position-mgmt-trading config.py — min_kline_num = 168
    Meaning: coin must have at least 168 candles of history (not a brand-new listing)
    """
    return len(df) >= min_kline_num


def calc_btc_confidence(btc_df: pd.DataFrame, date,
                        ma_periods: list = [20, 30, 40, 50]) -> float:
    """
    ⑧ BTC Multi-MA Trend Confidence
    Source: position-mgmt MovingAverage.py + 超混合 multi-offset averaging concept
    
    Instead of a single MA binary signal, we combine multiple MAs:
      MA(20), MA(30), MA(40), MA(50) — each votes "above" or "below"
      confidence = count(close > MA(n)) / len(periods)   →  0.0 ~ 1.0
    
    This reduces whipsaw: in choppy markets, short MAs flip while long MAs hold
    → confidence drops to 0.25-0.5 → strategy reduces exposure instead of all-in/all-out.
    """
    if btc_df is None or btc_df.empty:
        return 1.0
    max_n = max(ma_periods)
    btc_slice = btc_df[btc_df['candle_begin_time'].dt.normalize() <= date].tail(max_n * 3)
    if len(btc_slice) < max_n:
        return 1.0

    close = btc_slice['close']
    current = close.iloc[-1]
    votes = sum(1 for n in ma_periods if current > close.rolling(n, min_periods=1).mean().iloc[-1])
    return votes / len(ma_periods)




# ====================================================================
#  Stable coin / blacklist exclusion
#  Source: position-mgmt-trading config.py — stable_symbol list
# ====================================================================
STABLE_SYMBOLS = {
    'BKRW', 'USDC', 'USDP', 'TUSD', 'BUSD', 'FDUSD', 'DAI', 'EUR', 'GBP',
    'USBP', 'SUSD', 'PAXG', 'AEUR', 'EURI', 'USDS', 'USDE', 'USD1', 'RLUSD',
    'USTC', 'UST', 'FRAX',
}


def is_excluded(symbol: str) -> bool:
    """Check if symbol is a stablecoin or leveraged token (from source project blacklists)."""
    base = symbol.replace('-USDT', '')
    if base in STABLE_SYMBOLS:
        return True
    # Leveraged tokens: *UP, *DOWN, *BEAR, *BULL (from config.py filtering logic)
    for suffix in ('UP', 'DOWN', 'BEAR', 'BULL'):
        if base.endswith(suffix) and len(base) > len(suffix):
            return True
    return False


# ====================================================================
#  Combined: compute all factors + apply individual hard filters
# ====================================================================

def compute_all_factors(df: pd.DataFrame,
                        vol_fast: int = 5, vol_slow: int = 20,
                        mom_n: int = 20, zfstd_n: int = 20) -> dict:
    """
    Compute all selection + filter factors for one coin.
    Returns None if data insufficient or fails individual hard filters.
    """
    # ⑦ min_kline_num filter (from position-mgmt config.py)
    if not check_min_kline(df, min_kline_num=168):
        return None

    min_rows = max(vol_slow, mom_n, zfstd_n) + 5
    if len(df) < min_rows:
        return None

    try:
        # Selection factors
        vol_surge = calc_vol_surge(df, vol_fast, vol_slow)
        momentum = calc_momentum(df, mom_n)
        vol_price_div = calc_vol_price_divergence(df, vol_fast, vol_slow, mom_n)

        # Filter factors
        zfstd = calc_zfstd(df, zfstd_n)
        zfmeanq = calc_zfmeanq(df, zfstd_n)
        vol_mean_q = calc_volume_mean_q(df, vol_slow)

        vals = [vol_surge, momentum, vol_price_div, zfstd, zfmeanq, vol_mean_q]
        if any(np.isnan(v) for v in vals):
            return None

        return {
            'vol_surge': vol_surge,
            'momentum': momentum,
            'vol_price_div': vol_price_div,
            'zfstd': zfstd,
            'zfmeanq': zfmeanq,
            'vol_mean_q': vol_mean_q,
        }
    except Exception:
        return None


# ====================================================================
#  Cross-sectional scoring + filtering pipeline
# ====================================================================

def check_market_breadth(factor_records: list, threshold: float = 0.50) -> bool:
    """
    L2 Market Breadth Gate (币池级绝对硬门槛)

    Source: 超混合 val:>0.5 模式 + MovingAverage.py 原理
    Rule: If > 50% of eligible coins have negative 20d momentum → bear market → go cash
    Threshold 0.50 follows 超混合's pattern of using median (0.5) as absolute cutoff

    Returns True if market is healthy enough to trade.
    """
    if not factor_records:
        return False
    momentums = [r['momentum'] for r in factor_records]
    pct_positive = sum(1 for m in momentums if m > 0) / len(momentums)
    return pct_positive >= threshold


def check_selected_momentum(selected_df: pd.DataFrame) -> bool:
    """
    L3 Post-Selection Absolute Gate (选后级绝对硬门槛)

    Source: MovingAverage.py — equity > MA → hold; equity < MA → cash
    Adapted: If the AVERAGE momentum of selected top-N coins < 0,
             even the "best" coins are falling → liquidate all.

    This directly addresses: "百分位排第一但也预计会跌10% → 应该清仓"
    """
    if selected_df.empty:
        return False
    return selected_df['momentum'].mean() >= 0


def rank_and_select(factor_records: list, top_n: int = 5) -> pd.DataFrame:
    """
    Full pipeline with filters extracted from source projects:

    Relative filters (percentile / time-series quantile):
      ④ ZfStd pct:<0.8     — 超混合 ('ZfStd', n, 'pct:<0.8')
      ⑤ ZfMeanQ val:>0.5   — 超混合 ('ZfMeanQ', n, 'val:>0.5')
      ⑥ VolumeMeanQ val:>0.5 — 超混合 ('VolumeMeanQ', n, 'val:<0.5') inverted for long

    Absolute gates (force liquidation):
      L2 Market breadth: >50% negative momentum → cash
      L3 Post-selection: avg momentum < 0 → cash
    """
    df = pd.DataFrame(factor_records)
    if len(df) < 3:
        return df.head(0)

    # --- Winsorize ---
    for col in ['vol_surge', 'momentum', 'vol_price_div', 'zfstd', 'zfmeanq', 'vol_mean_q']:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # --- Filter ④: ZfStd pct:<0.8 (cross-sectional, remove top 20% volatile) ---
    zfstd_cutoff = df['zfstd'].quantile(0.80)
    df = df[df['zfstd'] <= zfstd_cutoff].copy()

    # --- Filter ⑤: ZfMeanQ val:>0.5 (time-series, keep "alive" coins) ---
    df = df[df['zfmeanq'] > 0.5].copy()

    # --- Filter ⑥: VolumeMeanQ val:>0.5 (time-series, keep active volume) ---
    df = df[df['vol_mean_q'] > 0.5].copy()

    if len(df) < 1:
        return df.head(0)

    # --- Rank by VolPriceDivergence (higher = better) ---
    df['score'] = df['vol_price_div'].rank(ascending=True, pct=True)
    df = df.sort_values('score', ascending=False)

    return df.head(top_n)
