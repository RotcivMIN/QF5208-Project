"""
Daily Crypto Coin Selection Strategy — "量在价先"

Core idea (one sentence):
    "每天从币池中，选出成交量正在异常放大、但价格还没跟上的币买入"

Factors:
    ① VolSurge      (量)   — vol_MA5 / vol_MA20, measures volume surge
    ② Momentum      (价)   — close.pct_change(20), measures price trend
    ③ VolPriceDiv   (量价) — VolSurge / (1+|Momentum|), the core signal
    ④ ZfStd         (过滤) — signed amplitude volatility, removes risky coins

Data source: Local CSV files from Binance (see data/download_data.py)
Backtest engine: Pure pandas (see backtest.py)

Adapted from:
    - position-mgmt-trading_v1.3.5 (PctChange factor)
    - 超混合策略精心随机_25_v2 (ZfStd, VolumeMean, CCI factors)
"""

from lumibot.strategies import Strategy
import numpy as np
import pandas as pd
import os

from strategies.factors import compute_all_factors, rank_and_select


class Strategy(Strategy):
    """
    "量在价先" Daily Coin Selection Strategy

    Each trading day:
      1. Load latest OHLCV data for all coins in the pool
      2. Compute 4 factors per coin
      3. Filter out high-volatility coins (ZfStd top 20%)
      4. Rank by VolPriceDivergence (volume surging, price stable)
      5. Select Top N coins, equal-weight rebalance
    """

    def initialize(self):
        self.sleeptime = "1D"

        # --- Data config ---
        self.data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
        self.lookback_bars = 60  # days of history for factor computation

        # --- Factor parameters ---
        self.vol_fast = 5       # VolSurge short MA window
        self.vol_slow = 20      # VolSurge long MA window
        self.mom_n = 20         # Momentum lookback
        self.zfstd_n = 20       # ZfStd lookback

        # --- Selection parameters ---
        self.top_n = 3              # number of coins to hold
        self.vol_filter_pct = 0.80  # remove top 20% volatile coins
        self.cash_buffer = 0.02     # keep 2% cash reserve

        # --- Discover coin pool from CSV files ---
        self.coin_pool = self._discover_coins()

        self.log_message(
            f"Initialized: {len(self.coin_pool)} coins in pool, "
            f"select top {self.top_n}"
        )

    def _discover_coins(self) -> list:
        """Scan data/ directory for available CSV files."""
        coins = []
        if not os.path.isdir(self.data_dir):
            return coins
        for f in sorted(os.listdir(self.data_dir)):
            if f.endswith('.csv') and '-USDT' in f:
                coins.append(f.replace('.csv', ''))
        return coins

    def _load_coin_data(self, symbol: str, as_of_date=None) -> pd.DataFrame:
        """Load CSV and return last `lookback_bars` rows up to as_of_date."""
        filepath = os.path.join(self.data_dir, f"{symbol}.csv")
        if not os.path.exists(filepath):
            return pd.DataFrame()

        df = pd.read_csv(filepath, parse_dates=['candle_begin_time'])
        df = df.sort_values('candle_begin_time').reset_index(drop=True)

        if as_of_date is not None:
            df = df[df['candle_begin_time'] <= pd.Timestamp(as_of_date)]

        return df.tail(self.lookback_bars)

    def on_trading_iteration(self):
        portfolio_value = self.get_portfolio_value()
        if portfolio_value <= 0:
            return

        # ----- 1. Compute factors for all coins -----
        records = []
        for symbol in self.coin_pool:
            df = self._load_coin_data(symbol)
            factors = compute_all_factors(
                df, self.vol_fast, self.vol_slow, self.mom_n, self.zfstd_n
            )
            if factors is not None:
                factors['symbol'] = symbol
                records.append(factors)

        if len(records) < 3:
            self.log_message("Not enough coins with valid factor data")
            return

        # ----- 2. Score, filter, and select top coins -----
        selected = rank_and_select(records, self.top_n, self.vol_filter_pct)

        if selected.empty:
            self.log_message("No coins passed filters")
            return

        selected_symbols = set(selected['symbol'].tolist())
        self.log_message(f"Selected: {selected_symbols}")
        self.log_message(f"Scores:\n{selected[['symbol','vol_surge','momentum','vol_price_div','zfstd','score']].to_string(index=False)}")

        # ----- 3. Rebalance: sell positions not selected -----
        for position in self.get_positions():
            sym = str(position.symbol)
            if sym not in selected_symbols and position.quantity > 0:
                order = self.create_order(sym, position.quantity, "sell")
                self.submit_order(order)

        # ----- 4. Buy selected coins (equal weight) -----
        investable = portfolio_value * (1 - self.cash_buffer)
        weight = 1.0 / len(selected_symbols)

        for symbol in selected_symbols:
            price = self.get_last_price(symbol)
            if price is None or price <= 0:
                continue

            target_value = investable * weight
            target_qty = target_value / price

            position = self.get_position(symbol)
            current_qty = position.quantity if position is not None else 0.0
            delta = target_qty - current_qty

            if abs(delta * price) < 1.0:
                continue

            side = "buy" if delta > 0 else "sell"
            order = self.create_order(symbol, abs(delta), side)
            self.submit_order(order)

        self.log_message(
            f"Portfolio=${portfolio_value:,.2f}, Cash=${self.get_cash():,.2f}"
        )
