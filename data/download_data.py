"""
Binance K-line Data Downloader
Uses ccxt to fetch public OHLCV data (no API key required).

Usage:
    python data/download_data.py

╔══════════════════════════════════════════════════════════════════╗
║  ⚠️  CCXT BROKER ID WARNING — 实盘前必读！                      ║
║                                                                  ║
║  ccxt 在源码中硬编码了 brokerId，下单时会自动携带，              ║
║  导致你的交易所返佣被 ccxt 开发者拿走。                          ║
║                                                                  ║
║  本脚本仅拉取公开K线数据，不受影响。                             ║
║                                                                  ║
║  如果你未来用 ccxt 做实盘下单，必须在初始化时覆盖：              ║
║                                                                  ║
║    exchange = ccxt.binance({                                     ║
║        'apiKey': 'YOUR_KEY',                                     ║
║        'secret': 'YOUR_SECRET',                                  ║
║        'options': {                                              ║
║            'brokerId': '',                                       ║
║            'broker': {'spot': '', 'swap': '', 'future': ''},     ║
║        }                                                         ║
║    })                                                            ║
║                                                                  ║
║  参考：https://github.com/ccxt/ccxt/issues (搜 brokerId)         ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import time
import ccxt
import pandas as pd
from datetime import datetime, timezone

# ============================================================
# Configuration
# ============================================================
DATA_DIR = os.path.join(os.path.dirname(__file__))
TIMEFRAME = '1d'        # Daily candles
SINCE = '2021-01-01'    # Start date
SLEEP_BETWEEN = 0.5     # Seconds between API calls (rate limit)

# Top coins by market cap (USDT pairs on Binance)
# Update this list as needed
TOP_SYMBOLS = [
    'BTC/USDT', 'ETH/USDT', 'BNB/USDT', 'SOL/USDT', 'XRP/USDT',
    'ADA/USDT', 'DOGE/USDT', 'AVAX/USDT', 'DOT/USDT', 'LINK/USDT',
    'TRX/USDT', 'MATIC/USDT', 'UNI/USDT', 'ATOM/USDT', 'LTC/USDT',
    'ETC/USDT', 'FIL/USDT', 'APT/USDT', 'ARB/USDT', 'OP/USDT',
    'NEAR/USDT', 'IMX/USDT', 'INJ/USDT', 'RUNE/USDT', 'FTM/USDT',
    'AAVE/USDT', 'GRT/USDT', 'ALGO/USDT', 'SAND/USDT', 'MANA/USDT',
    'AXS/USDT', 'THETA/USDT', 'ICP/USDT', 'EGLD/USDT', 'XLM/USDT',
    'VET/USDT', 'HBAR/USDT', 'EOS/USDT', 'FLOW/USDT', 'CHZ/USDT',
    'CRV/USDT', 'LDO/USDT', 'SNX/USDT', 'DYDX/USDT', 'COMP/USDT',
    'MKR/USDT', 'SUSHI/USDT', 'YFI/USDT', 'ZEC/USDT', 'DASH/USDT',
    'ENS/USDT', 'BAL/USDT', '1INCH/USDT', 'CELO/USDT', 'KAVA/USDT',
    'SUI/USDT', 'SEI/USDT', 'TIA/USDT', 'JUP/USDT', 'WLD/USDT',
    'PEPE/USDT', 'WIF/USDT', 'BONK/USDT', 'FLOKI/USDT', 'NOT/USDT',
    'RENDER/USDT', 'FET/USDT', 'AGIX/USDT', 'OCEAN/USDT', 'TAO/USDT',
    'STX/USDT', 'CFX/USDT', 'ROSE/USDT', 'ZIL/USDT', 'ONE/USDT',
    'MASK/USDT', 'GMX/USDT', 'PENDLE/USDT', 'SSV/USDT', 'BLUR/USDT',
    'ENJ/USDT', 'GALA/USDT', 'APE/USDT', 'LOOM/USDT', 'STORJ/USDT',
    'SKL/USDT', 'CELR/USDT', 'ANKR/USDT', 'IOTA/USDT', 'ZRX/USDT',
    'BAT/USDT', 'ICX/USDT', 'ONT/USDT', 'QTUM/USDT', 'NEO/USDT',
    'WAVES/USDT', 'KSM/USDT', 'BAND/USDT', 'RSR/USDT', 'RLC/USDT',
]


def create_exchange():
    """
    Create ccxt Binance instance for PUBLIC data only.
    No API key needed. Broker ID does not affect public endpoints.
    """
    return ccxt.binance({
        'enableRateLimit': True,
        'options': {
            # Override broker IDs — good practice even for public calls
            'brokerId': '',
            'broker': {'spot': '', 'swap': '', 'future': ''},
        }
    })


def fetch_ohlcv(exchange, symbol, timeframe='1d', since_str='2021-01-01'):
    """Fetch all OHLCV data for a symbol from `since` to now."""
    since_ts = int(datetime.strptime(since_str, '%Y-%m-%d').replace(
        tzinfo=timezone.utc).timestamp() * 1000)

    all_data = []
    while True:
        candles = exchange.fetch_ohlcv(symbol, timeframe, since=since_ts, limit=1000)
        if not candles:
            break
        all_data.extend(candles)
        since_ts = candles[-1][0] + 1  # next ms after last candle
        if len(candles) < 1000:
            break
        time.sleep(SLEEP_BETWEEN)

    return all_data


def save_to_csv(data, symbol, data_dir):
    """Convert raw OHLCV to DataFrame and save as CSV."""
    df = pd.DataFrame(data, columns=[
        'timestamp', 'open', 'high', 'low', 'close', 'volume'
    ])
    df['candle_begin_time'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
    df['candle_begin_time'] = df['candle_begin_time'].dt.tz_localize(None)

    # Calculate quote_volume (approx: volume * typical price)
    df['quote_volume'] = df['volume'] * (df['open'] + df['high'] + df['low'] + df['close']) / 4

    # Final columns matching the expected format
    df = df[['candle_begin_time', 'open', 'high', 'low', 'close', 'volume', 'quote_volume']]
    df = df.sort_values('candle_begin_time').drop_duplicates('candle_begin_time')

    filename = symbol.replace('/', '-') + '.csv'
    filepath = os.path.join(data_dir, filename)
    df.to_csv(filepath, index=False)
    return filepath, len(df)


def main():
    print(__doc__)  # Print the broker ID warning banner

    os.makedirs(DATA_DIR, exist_ok=True)
    exchange = create_exchange()

    # Load available markets
    exchange.load_markets()
    available = set(exchange.symbols)

    success, skipped = 0, 0
    for symbol in TOP_SYMBOLS:
        if symbol not in available:
            print(f"  ⏭  {symbol} — not available on Binance, skipping")
            skipped += 1
            continue

        try:
            data = fetch_ohlcv(exchange, symbol, TIMEFRAME, SINCE)
            if not data:
                print(f"  ⏭  {symbol} — no data returned, skipping")
                skipped += 1
                continue

            filepath, n_rows = save_to_csv(data, symbol, DATA_DIR)
            print(f"  ✅  {symbol} — {n_rows} rows → {os.path.basename(filepath)}")
            success += 1
        except Exception as e:
            print(f"  ❌  {symbol} — error: {e}")
            skipped += 1

    print(f"\nDone: {success} downloaded, {skipped} skipped.")
    print(f"Data saved to: {DATA_DIR}")


if __name__ == '__main__':
    main()
