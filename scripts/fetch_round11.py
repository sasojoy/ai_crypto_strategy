"""
Data for round 11 (RESEARCH_FINDINGS.md "第十一輪 V"). Download only after
the pre-registration commit.

  python scripts/fetch_round11.py list    # print the new-coin selection, download nothing
  python scripts/fetch_round11.py         # download

1. The 50 universe coins: 1H bars and funding from 2026-09-01 to now
   -> data/backtest_cache/holdout_2026q4/
2. NEW coins, never used in this project: every Binance USDT-margined
   perpetual that is trading now, was onboarded on or before 2022-12-31,
   is a single coin (no index contracts, no stablecoins) and is not one
   of the 50 -> data/backtest_cache/universe2/ (bars and funding from the
   listing date). The rule is fixed here; the list is whatever it yields.
"""
import os
import sys
import time

import ccxt
import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else ''
sys.argv = sys.argv[:1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_holdout_2026 import coins as universe  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'data', 'backtest_cache')
ONBOARD_MAX = pd.Timestamp('2023-01-01')
STABLE = {'USDC', 'BUSD', 'TUSD', 'FDUSD', 'DAI', 'USDP', 'UST', 'USTC'}


def new_coins(ex):
    have = set(universe())
    out = []
    for m in ex.markets.values():
        info = m.get('info', {})
        if not (m.get('swap') and m.get('linear') and m.get('quote') == 'USDT' and m.get('settle') == 'USDT'):
            continue
        if info.get('contractType') != 'PERPETUAL' or info.get('status') != 'TRADING' or info.get('underlyingType') != 'COIN':
            continue
        base = m['base']
        if base in have or base in STABLE:
            continue
        if pd.Timestamp(int(info['onboardDate']), unit='ms') >= ONBOARD_MAX:
            continue
        out.append(base)
    return sorted(out)


def fetch(ex, base, start, out_dir):
    sym = f'{base}/USDT:USDT'
    now = ex.milliseconds()
    rows, since = [], ex.parse8601(start)
    while since < now:
        batch = ex.fetch_ohlcv(sym, '1h', since=since, limit=1500)
        if not batch:
            break
        rows += batch
        since = batch[-1][0] + 1
        if len(batch) < 2:
            break
    px = pd.DataFrame(rows, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    px['timestamp'] = pd.to_datetime(px['timestamp'], unit='ms')
    px.drop_duplicates('timestamp').to_csv(os.path.join(out_dir, f'{base}_USDT_1h.csv'), index=False)
    rows, since = [], ex.parse8601(start)
    while since < now:
        batch = ex.fetch_funding_rate_history(sym, since=since, limit=1000)
        if not batch:
            break
        rows += [(x['timestamp'], x['fundingRate']) for x in batch]
        since = batch[-1]['timestamp'] + 1
        if len(batch) < 2:
            break
    fr = pd.DataFrame(rows, columns=['timestamp', 'funding_rate'])
    fr['timestamp'] = pd.to_datetime(fr['timestamp'], unit='ms')
    fr.drop_duplicates('timestamp').to_csv(os.path.join(out_dir, f'{base}_USDT_funding.csv'), index=False)
    print(f"  {base}: {len(px)} bars {px['timestamp'].min()} .. {px['timestamp'].max()}, {len(fr)} funding rows", flush=True)


def main():
    ex = ccxt.binanceusdm({'enableRateLimit': True})
    ex.load_markets()
    fresh = new_coins(ex)
    print(f'new coins ({len(fresh)}): ' + ' '.join(fresh), flush=True)
    if MODE == 'list':
        return
    for sub, names, start in (('holdout_2026q4', universe(), '2026-09-01T00:00:00Z'), ('universe2', fresh, '2019-09-01T00:00:00Z')):
        out_dir = os.path.join(CACHE, sub)
        os.makedirs(out_dir, exist_ok=True)
        for b in names:
            if os.path.exists(os.path.join(out_dir, f'{b}_USDT_funding.csv')):
                continue
            for attempt in range(5):
                try:
                    fetch(ex, b, start, out_dir)
                    break
                except Exception as e:  # network hiccup: wait and retry the coin
                    print(f'  {b}: {type(e).__name__} {e} (attempt {attempt + 1})', flush=True)
                    time.sleep(10)
            time.sleep(0.2)


if __name__ == '__main__':
    main()
