"""
即時進場訊號（唯讀，不下單）。常駐程式：15 分 K 收盤後約 1～3 秒內抓幣安 BTC、ETH 的 K 線、判斷、發 Telegram。

  * 收盤前 2 分鐘：用「假設現在就收盤」先算一次，可能成立就發 👀 預告（近 180 天：84% 會成立，抓到 88% 的訊號）；沒成立會通知取消。
  * 收盤：等新的一根出現（代表上一根已定案）→ signal_monitor.compute → 發通知。規則與回測同一份（signal_rules.py）。
  * Telegram 指令用長輪詢，傳了馬上回。getUpdates 只能有一個程式在收，所以 planner.py 不再收指令。
  * 歷史 K 線仍來自 survival_monitor 的 state/survival_bars.npz（只讀），這裡只在記憶體裡補上最新幾根。

排程 PaperTrading-SignalLive 每分鐘啟動一次，已在跑就不重複（IgnoreNew＋本機 port 鎖），所以當掉或重開機登入後一分鐘內會自己回來。
程式檔有改就自己結束，由排程帶起新版。狀態：state/live_state.json、state/live_heartbeat.json、state/signal_snapshot.json。

  ..\\venv\\Scripts\\python.exe -X utf8 signal_live.py --check   # 抓一次即時資料並印出判斷，不發通知、不改狀態
"""
import os, socket, sys, threading, time, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import src.tasklog  # noqa: E402,F401
import requests  # noqa: E402
import planner as P  # noqa: E402
import signal_monitor as M  # noqa: E402
import health  # noqa: E402

LIVE = os.path.join(P.STATE, 'live_state.json')
OFFSET = os.path.join(P.STATE, 'tg_offset.json')
BEAT = os.path.join(P.STATE, 'live_heartbeat.json')
FAPI = 'https://fapi.binance.com/fapi/v1'
STEP = M.STEP
EARLY_MS = 120_000             # 預告：收盤前 2 分鐘
LOCK_PORT = 47613
WATCH = [os.path.join(HERE, f) for f in ('signal_live.py', 'signal_monitor.py', 'signal_rules.py', 'survival_signals.py', 'planner.py', 'health.py', 'trade_check.py', 'signal_stats.json')]
http = requests.Session()


class Feed:
    """BTC、ETH 最新幾根 15m K 線。"""

    def __init__(self):
        self.off = 0.0         # 幣安時間 − 本機時間（毫秒）
        self.stored = None

    def now(self):
        return time.time() * 1000 + self.off

    def sync(self):
        a = time.time() * 1000
        s = http.get(f'{FAPI}/time', timeout=8).json()['serverTime']
        b = time.time() * 1000
        self.off = s - (a + b) / 2

    def reload(self):
        m = os.path.getmtime(M.BARS)
        if self.stored is None or m != self.stored[0]:
            D, T, S = M.load_bars()
            self.stored = (m, D, T, S)
            return True
        return False

    def rows(self, start_ms):
        """{幣: [[開盤時間, O, H, L, C, 成交額], ...]}，最後一根可能還沒收盤。"""
        out = {}
        for c in M.COINS:
            r = http.get(f'{FAPI}/klines', params=dict(symbol=c + 'USDT', interval='15m', startTime=int(start_ms), limit=1500), timeout=8)
            r.raise_for_status()
            out[c] = [[int(k[0]), *map(float, k[1:5]), float(k[7])] for k in r.json()]
        return out

    def next_open(self):
        return M.W0 + self.stored[2] * STEP       # 檔案裡還沒有的第一根的開盤時間

    def state(self, end_ms, provisional=False):
        """算到 end_ms 收盤為止。還沒定案就回傳 None；provisional 時把進行中的那根當成已收盤。"""
        _, D, T, SYMS = self.stored
        start = min(self.next_open(), end_ms - STEP)
        rows = self.rows(start)
        if not provisional and any(not r or r[-1][0] < end_ms for r in rows.values()):
            return None                           # 下一根還沒出現，上一根可能還會變
        extra = {c: [k for k in r if self.next_open() <= k[0] < end_ms] for c, r in rows.items()}
        want = max(0, int((end_ms - self.next_open()) // STEP))
        if any([k[0] for k in e] != [self.next_open() + i * STEP for i in range(want)] for e in extra.values()):
            raise RuntimeError('K 線有缺')
        return M.compute(D, T, SYMS, extra)


def send(text):
    """通知不能掉：失敗重試。"""
    for i in range(4):
        r = P.tg('sendMessage', data=dict(chat_id=os.getenv('TELEGRAM_CHAT_ID'), text=text[:4000]))
        if r and r.get('ok'):
            print(text.splitlines()[0])
            return True
        time.sleep(1 + 2 * i)
    print('沒送出：', text)
    return False


def commands():
    """Telegram 長輪詢（獨立執行緒）。"""
    cid = str(os.getenv('TELEGRAM_CHAT_ID') or '')
    off = P.load_json(OFFSET, None)
    if off is None:
        off = P.load_json(P.PSTATE, {}).get('tg_offset', 0)
    while True:
        r = P.tg('getUpdates', data=dict(offset=off, timeout=20, allowed_updates='["message"]'))
        if not r or not r.get('ok'):
            time.sleep(5)
            continue
        for u in r['result']:
            off = u['update_id'] + 1
            P.save_json(OFFSET, off)
            msg = u.get('message') or {}
            if str(msg.get('chat', {}).get('id')) != cid:
                continue
            try:
                if P.reply((msg.get('text') or '').strip().lower()):
                    s = P.build_snapshot()
                    P.write_page(s, P.PAGE)
                    P.send(P.summary_text(s)); P.send_page()
            except Exception:
                traceback.print_exc()
                P.send('這則指令處理失敗，請再傳一次。')


def early_calls(s, end_ms):
    """假設現在收盤會成立的新訊號。"""
    return [p for p in s['tail'] if p['signal_ms'] == end_ms and p['status'] == 'PENDING']


def main():
    lock = socket.socket()
    try:
        lock.bind(('127.0.0.1', LOCK_PORT))
    except OSError:
        return                                    # 已經有一支在跑
    mt = {f: os.path.getmtime(f) for f in WATCH}
    st = P.load_json(LIVE, None) or dict(signals=P.load_json(P.PSTATE, {}).get('signals', {}), last=0)
    feed, early, early_done, beat, err, fresh = Feed(), {}, 0, 0, 0, False
    hmem = {}                                     # planner 停擺的提醒狀態（只在記憶體）
    threading.Thread(target=commands, daemon=True).start()
    print('啟動')
    while True:
        try:
            if time.time() - beat > 20:
                beat = time.time(); P.save_json(BEAT, dict(t=beat))
                if any(os.path.getmtime(f) != m for f, m in mt.items()):
                    print('程式有更新，重新啟動')
                    return
                health.watch(hmem, send, only=('planner',))
            fresh = feed.reload() or fresh        # 處理成功才清掉，中途失敗會再試
            now = feed.now(); end = int(now // STEP * STEP); nxt = end + STEP
            if st['last'] < end:                  # 有新的收盤還沒處理
                s = feed.state(end)
                if s is None:
                    time.sleep(0.3)
                    continue
                msgs = M.diff(s, st['signals'], feed.now())
                hit = {p['coin'] for p in s['tail'] if p['signal_ms'] == end}
                for c, d in early.items():
                    if c not in hit:
                        msgs.append(f'✖ {c} {M.DIR[d]}的預告沒成立（收盤不符條件），不用掛單。')
                for t in msgs:
                    send(t)
                early, fresh = {}, False
                st['last'] = end
                P.save_json(LIVE, st); P.save_json(P.SIGNAL, s)
                print(f'{M.tw(end)} 收盤判斷完成，距收盤 {(feed.now() - end) / 1000:.1f} 秒，{len(msgs)} 則通知')
            elif fresh:                           # survival_monitor 寫入新資料：補 50 幣爆量與資金費率
                s = feed.state(end)
                if s:
                    for t in M.diff(s, st['signals'], feed.now()):
                        send(t)
                    P.save_json(LIVE, st); P.save_json(P.SIGNAL, s)
                    fresh = False
            elif nxt - now <= EARLY_MS and early_done != nxt:
                early_done = nxt
                feed.sync()
                for p in early_calls(feed.state(nxt, provisional=True), nxt):
                    early[p['coin']] = p['d']
                    send(M.msg_early(p, nxt))
            if err >= 5:
                send('✅ 進場訊號恢復正常。')
            err = 0
        except Exception as ex:
            err += 1
            print('錯誤', type(ex).__name__, ex if not isinstance(ex, requests.RequestException) else '')
            if err == 5:
                traceback.print_exc()
                send(f'⚠ 進場訊號連續失敗（{type(ex).__name__}），恢復前不會有新訊號，會自動重試。')
            time.sleep(min(60, 1.5 ** err))
            continue
        left = (STEP - feed.now() % STEP) / 1000   # 離下次收盤幾秒；收盤前睡到剛好
        time.sleep(min(5, max(0.05, left + 0.1)))


def check():
    f = Feed(); f.sync(); f.reload()
    end = int(f.now() // STEP * STEP)
    t = time.time(); s = f.state(end)
    print(f'時鐘差 {f.off:.0f} 毫秒，抓價＋判斷 {time.time() - t:.2f} 秒\n')
    print(M.now_text(s, M.live_prices()))
    print('\n假設現在收盤會成立：', early_calls(f.state(end + STEP, provisional=True), end + STEP) or '沒有')


if __name__ == '__main__':
    check() if '--check' in sys.argv else main()
