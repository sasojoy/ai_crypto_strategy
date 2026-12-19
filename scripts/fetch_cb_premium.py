"""
Fetch 1H closes for the Coinbase-premium study (round 20 CP): Bitstamp BTC/USD and ETH/USD (Coinbase's API is blocked on this network: DNS resolves to a block page), Binance spot
BTC/USDT and ETH/USDT, 2020-01-01 .. now. Public endpoints only (ccxt, no keys).
DEV rows (< 2026-01-01) -> data/backtest_cache/cbprem/<name>_dev.csv
2026 rows             -> data/backtest_cache/cbprem/<name>_2026.csv   (not read until a pass)
"""
import os
import sys
import time

import ccxt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'backtest_cache', 'cbprem')
SPLIT = pd.Timestamp('2026-01-01')
START = int(pd.Timestamp('2020-01-01').timestamp() * 1000)
PAIRS = [('bitstamp', 'BTC/USD', 'us_btc'), ('bitstamp', 'ETH/USD', 'us_eth'),
         ('binance', 'BTC/USDT', 'bn_btc'), ('binance', 'ETH/USDT', 'bn_eth')]


def fetch(ex, sym, limit):
    rows, since, now = [], START, ex.milliseconds()
    while since < now:
        for attempt in range(5):
            try:
                batch = ex.fetch_ohlcv(sym, '1h', since=since, limit=limit)
                break
            except Exception as e:  # noqa: BLE001
                print(f'  retry {attempt}: {e}', flush=True)
                time.sleep(3 * (attempt + 1))
        else:
            raise RuntimeError('fetch failed')
        if not batch:
            since += limit * 3600_000
            continue
        rows += batch
        nxt = batch[-1][0] + 3600_000
        since = nxt if nxt > since else since + limit * 3600_000
        time.sleep(ex.rateLimit / 1000)
    df = pd.DataFrame(rows, columns=['ts', 'open', 'high', 'low', 'close', 'volume']).drop_duplicates('ts')
    df['timestamp'] = pd.to_datetime(df.ts, unit='ms')
    return df.drop(columns='ts').sort_values('timestamp')


def main():
    os.makedirs(OUT, exist_ok=True)
    for exid, sym, name in PAIRS:
        ex = getattr(ccxt, exid)({'enableRateLimit': True})
        df = fetch(ex, sym, 1000)
        df[df.timestamp < SPLIT].to_csv(os.path.join(OUT, f'{name}_dev.csv'), index=False)
        df[df.timestamp >= SPLIT].to_csv(os.path.join(OUT, f'{name}_2026.csv'), index=False)
        dev = df[df.timestamp < SPLIT]
        print(f'{name}: dev rows {len(dev)} {dev.timestamp.min()} .. {dev.timestamp.max()}  (2026 rows saved, not shown)', flush=True)


if __name__ == '__main__':
    sys.exit(main())
