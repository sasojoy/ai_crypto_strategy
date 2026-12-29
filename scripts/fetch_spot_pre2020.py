"""
Download Binance SPOT daily klines (UTC days) of every USDT pair that traded before 2020, from the public
archive data.binance.vision, months 2017-08..2019-12. Includes pairs delisted since (no survivorship filter).
Output: data/backtest_cache/spot_pre2020/<BASE>_USDT_1d.csv (timestamp, open, high, low, close, volume[base]).
Usage: fetch_spot_pre2020.py
"""
import io
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data', 'backtest_cache', 'spot_pre2020')
S3 = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
WEB = 'https://data.binance.vision/'
PRE = 'data/spot/monthly/klines/'
MONTHS = [f'{y}-{m:02d}' for y in (2017, 2018, 2019) for m in range(1, 13) if (y, m) >= (2017, 8)]


def get(url, **kw):
    for i in range(6):
        try:
            r = requests.get(url, timeout=30, **kw)
            if r.status_code == 200:
                return r
        except requests.RequestException:
            pass
        time.sleep(1 + 2 * i)
    raise RuntimeError(f'failed: {url} {kw}')


def listing(prefix, tag):
    out, marker = [], ''
    while True:
        x = get(S3, params={'delimiter': '/', 'prefix': prefix, 'marker': marker}).text
        got = re.findall(f'<{tag}>([^<]+)</{tag}>', x)
        out += got
        if '<IsTruncated>true</IsTruncated>' not in x:
            return out
        marker = re.findall('<NextMarker>([^<]+)</NextMarker>', x)[0] if '<NextMarker>' in x else got[-1]


def one(sym):
    keys = [k for k in listing(f'{PRE}{sym}/1d/', 'Key') if k.endswith('.zip') and k[-11:-4] in MONTHS]
    if not keys:
        return sym, 0
    parts = []
    for k in sorted(keys):
        z = zipfile.ZipFile(io.BytesIO(get(WEB + k).content))
        parts.append(pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(6), names=['timestamp', 'open', 'high', 'low', 'close', 'volume']))
    d = pd.concat(parts).drop_duplicates('timestamp').sort_values('timestamp')
    d['timestamp'] = pd.to_datetime(d['timestamp'], unit='ms')
    d.to_csv(os.path.join(OUT, f'{sym[:-4]}_USDT_1d.csv'), index=False)
    return sym, len(d)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    syms = [p[len(PRE):-1] for p in listing(PRE, 'Prefix')]
    usdt = sorted(s for s in syms if s.endswith('USDT'))
    print(f'{len(syms)} spot symbols, {len(usdt)} USDT pairs', flush=True)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, usdt))
    got = [(s, n) for s, n in res if n]
    print(f'{len(got)} USDT pairs with daily bars before 2020; rows {sum(n for _, n in got)}')
    print(' '.join(f'{s[:-4]}:{n}' for s, n in got))
