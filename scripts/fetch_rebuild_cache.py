"""
Rebuild the git-ignored data cache of the daily-model rounds (40-46) in a fresh checkout, from the public
Binance archive data.binance.vision (USDT-M futures monthly 1H klines and monthly funding rates). The REST API
(fapi.binance.com) is geo-blocked from the cloud sessions; the archive holds the same bars.
Writes, dev dates only (bars 2019-09 .. 2025-12; nothing of 2026):
  data/backtest_cache/<B>_USDT_1h_extended.csv              the 5 ORIGINAL coins
  data/backtest_cache/universe_1h/<B>_USDT_1h.csv           the other 45 of the 50 pool (forward_frozen_cutoffs.json)
  data/backtest_cache/funding_basket/<B>_USDT_funding.csv   ORIGINAL + MAJORS
  data/backtest_cache/funding_universe/<B>_USDT_funding.csv the other 35
  data/backtest_cache/universe2/<B>_USDT_1h.csv, _funding.csv   the 54 pool (list fixed by round 11's rule,
                                                            RESEARCH_FINDINGS.md "第十一輪")
Some monthly kline files of the archive end a few days early (e.g. 2022-02, 2022-03); every missing hour inside
a coin's range is taken from the archive's daily files (step 2, also run on its own: fetch_rebuild_cache.py fill).
Usage: fetch_rebuild_cache.py [fill]
"""
import io
import json
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, 'data', 'backtest_cache')
WEB = 'https://data.binance.vision/data/futures/um/monthly/'
MONTHS = [f'{y}-{m:02d}' for y in range(2019, 2026) for m in range(1, 13) if (y, m) >= (2019, 9)]
ORIGINAL = ['BTC', 'ETH', 'SOL', 'NEAR', 'AVAX']
MAJORS = ['BNB', 'XRP', 'DOGE', 'ADA', 'LINK', 'LTC', 'DOT', 'BCH', 'TRX', 'UNI']
NEW54 = ('1000LUNC 1000XEC 1INCH ANKR API3 ARPA AXS BAND BAT BEL C98 CELR CHR CHZ CTSI DUSK DYDX EGLD ENJ FLOW GMT '
         'GTC HOT IMX IOST IOTX KAVA KNC KSM LPT LUNA2 MANA MASK MTL NEO OGN ONT QTUM RLC ROSE RSR RVN SFP SKL SNX '
         'SPELL SUSHI THETA VET WOO XTZ YFI ZIL ZRX').split()
END = pd.Timestamp('2026-01-01')


def get(url):
    for i in range(6):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code in (200, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(1 + 2 * i)
    raise RuntimeError(url)


def monthly(kind, sym):
    parts = []
    for m in MONTHS:
        url = f'{WEB}klines/{sym}/1h/{sym}-1h-{m}.zip' if kind == 'k' else f'{WEB}fundingRate/{sym}/{sym}-fundingRate-{m}.zip'
        r = get(url)
        if r.status_code != 200:
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, dtype=str)
        d = d[pd.to_numeric(d[0], errors='coerce').notna()]       # drop a header row when the file has one
        parts.append(d)
    return pd.concat(parts) if parts else None


def fill(job):
    """Fill missing hours of a bar file from the archive's daily kline files."""
    b, pbar, _ = job
    px = pd.read_csv(pbar, parse_dates=['timestamp'])
    grid = pd.date_range(px.timestamp.min(), px.timestamp.max(), freq='h')
    miss = sorted({t.strftime('%Y-%m-%d') for t in grid.difference(pd.DatetimeIndex(px.timestamp))})
    add = []
    for dd in miss:
        r = get(f'{WEB.replace("monthly", "daily")}klines/{b}USDT/1h/{b}USDT-1h-{dd}.zip')
        if r.status_code != 200:
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        d = pd.read_csv(z.open(z.namelist()[0]), header=None, dtype=str)
        d = d[pd.to_numeric(d[0], errors='coerce').notna()]
        x = pd.DataFrame({'timestamp': pd.to_datetime(d[0].astype('int64'), unit='ms')})
        for k, c in zip(('open', 'high', 'low', 'close', 'volume'), (1, 2, 3, 4, 5)):
            x[k] = d[c].astype(float).values
        add.append(x)
    if add:
        px = pd.concat([px] + add).drop_duplicates('timestamp').sort_values('timestamp')
        px.to_csv(pbar, index=False)
    left = len(pd.date_range(px.timestamp.min(), px.timestamp.max(), freq='h')) - len(px)
    print(f'  {b}: {len(miss)} days with missing hours, {len(add)} filled, hours still missing {left}', flush=True)


def one(job):
    b, pbar, pfund = job
    sym = f'{b}USDT'
    if pbar and not os.path.exists(pbar):
        d = monthly('k', sym)
        px = pd.DataFrame({'timestamp': pd.to_datetime(d[0].astype('int64'), unit='ms')})
        for k, c in zip(('open', 'high', 'low', 'close', 'volume'), (1, 2, 3, 4, 5)):
            px[k] = d[c].astype(float).values
        px = px[px.timestamp < END].drop_duplicates('timestamp').sort_values('timestamp')
        px.to_csv(pbar, index=False)
    if pfund and not os.path.exists(pfund):
        d = monthly('f', sym)
        fr = pd.DataFrame({'timestamp': pd.to_datetime(d[0].astype('int64'), unit='ms'), 'funding_rate': d[2].astype(float).values})
        fr = fr[fr.timestamp < END].drop_duplicates('timestamp').sort_values('timestamp')
        fr.to_csv(pfund, index=False)
    print(f'  {b} done', flush=True)
    return b


if __name__ == '__main__':
    for sub in ('universe_1h', 'funding_basket', 'funding_universe', 'universe2'):
        os.makedirs(os.path.join(CACHE, sub), exist_ok=True)
    pool50 = sorted(json.load(open(os.path.join(ROOT, 'scripts', 'forward_frozen_cutoffs.json'))))
    jobs = []
    for b in pool50:
        bar = os.path.join(CACHE, f'{b}_USDT_1h_extended.csv') if b in ORIGINAL else os.path.join(CACHE, 'universe_1h', f'{b}_USDT_1h.csv')
        fund = os.path.join(CACHE, 'funding_basket' if b in ORIGINAL + MAJORS else 'funding_universe', f'{b}_USDT_funding.csv')
        jobs.append((b, bar, fund))
    for b in NEW54:
        jobs.append((b, os.path.join(CACHE, 'universe2', f'{b}_USDT_1h.csv'), os.path.join(CACHE, 'universe2', f'{b}_USDT_funding.csv')))
    with ThreadPoolExecutor(8) as ex:
        if len(sys.argv) < 2 or sys.argv[1] != 'fill':
            list(ex.map(one, jobs))
        list(ex.map(fill, jobs))
    print(f'{len(jobs)} coins')
