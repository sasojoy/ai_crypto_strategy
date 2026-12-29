"""
進場訊號＋策略規劃台（唯讀，不下單、不改任何監控的 state、不改交易員）

每分鐘由排程 PaperTrading-Planner 執行一次（pythonw.exe，不開視窗），做下面幾件事（進場訊號與 Telegram 指令由常駐的 signal_live.py 處理，這裡只看它有沒有在跑）：

  1. 儀表板：survival_monitor 更新狀態後，重建 state/planner.html（市場狀態、十天挑戰進度、備案、決策日程，
     加上用回測分布的情境試算器）和 state/planner_snapshot.json。電腦上直接用瀏覽器打開 planner.html。
  2. Telegram 指令的內容（由 signal_live.py 收訊息後呼叫；只回應 .env 的 TELEGRAM_CHAT_ID）：
       /now     現在能不能進場、做多還是做空、停損停利放哪、還缺什麼條件
       想多 BTC   開單前評估（trade_check.py）：現在的情境、歷史上同情境進場的結果、停損與倉位、冷靜檢查
       多 BTC 45600   自己開的單，算停損停利（空同理，任何幣安永續幣種）
       /status  模擬盤文字摘要 + 儀表板 HTML 檔（手機點開就是整頁）
       /compare 背景對照（5R、10R、順勢、雙順、雙順10R，signal_compare.py）目前的結果
       /survival 養蠱各組已結束場次對照警戒線（每週一台北 09:00 也會自動發一次）
       /carry   備案 B（橫截面資金費率套息，carry_monitor.py）的每週紙上紀錄
       /crowd   備案 C（散戶多空比擁擠→做空 5 天，crowd_short_monitor.py）的前向紀錄
       /health  各服務多久前更新過（health.py）
       /help    指令說明
  3. 決策提醒（只在有變化時發，平常安靜）：
       * BTC 資金費率 30 日年化跨過 10%（研究的「狂熱閘門」，備案 D 的開關）
       * 模擬盤停擺超過 1 小時／恢復
       * 任何一個服務停擺／恢復（health.py：即時訊號、行情更新、背景對照、備案 C；planner 自己由 signal_live.py 盯）
       * 2026-12-28 台北 09:00 起自動跑 survival_checkpoint.py --until 2026-12-27，把結論發出來（封存檔沒出就每小時重試）
       * 2027-03-28 正式判定日提醒

資料來源：state/survival_state.json、state/survival_bars.npz（survival_monitor.py 寫的）、survival_traders.json、
planner_backtest.json（build_planner_data.py 從回測走查整理）。這支程式只讀它們，自己的狀態在 state/planner_*.json。

手動：
  ..\\venv\\Scripts\\python.exe planner.py --build --no-telegram   # 只重建儀表板並印出摘要
  ..\\venv\\Scripts\\python.exe planner.py --artifact DIR           # 輸出手機用的試算器頁（不含即時資料）
"""
import argparse, html, json, os, re, subprocess, sys, time
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import src.tasklog  # noqa: E402,F401  (pythonw: stdout/stderr -> logs/tasks/planner.log)

import numpy as np  # noqa: E402
import requests  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

sys.path.insert(0, HERE)
import signal_monitor as sig  # noqa: E402
import health  # noqa: E402

load_dotenv(os.path.join(ROOT, '.env'))
STATE = os.path.join(HERE, 'state')
SNAP = os.path.join(STATE, 'planner_snapshot.json')
PSTATE = os.path.join(STATE, 'planner_state.json')
PAGE = os.path.join(STATE, 'planner.html')
SIGNAL = os.path.join(STATE, 'signal_snapshot.json')
NOWIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

W0_MS = 1735689600000          # 2025-01-01 UTC，survival_monitor 的格子起點
STEP_MS = 15 * 60 * 1000
GATE = 10.0                    # BTC 資金費率 30 日年化 > 10% = 閘門開（RESEARCH_FINDINGS.md 2026-10-24 定義）
CHECKPOINT_AT = datetime(2026, 12, 28, 1, 0, tzinfo=timezone.utc)   # 台北 09:00
CHECKPOINT_UNTIL = '2026-12-27'
FINAL_DAY = datetime(2027, 3, 28, tzinfo=timezone.utc)

GROUPS = [  # objective, 顯示名稱, 類型, 事先登記的「明顯差於回測」線, 回測預期
    ('ev2x_P',   '大幣收益型（2 倍，BTC/ETH）', 'ev',   4700, '5,379'),
    ('ev2x_N',   '收益全押型（2 倍）',          'ev',   4700, '5,246'),
    ('ev2x',     '收益型（2 倍，第一組）',       'ev',   4500, '5,150'),
    ('surv4x_L', '全押型（4 倍）',              'surv', 0.10, '20%'),
    ('surv4x',   '生存型（4 倍，第一組）',       'surv', 0.10, '18%'),
]
BACKUPS = [  # 代號, 名稱, 要找的排程, 說明
    ('B', '資金費率套息 K1', ['LiveTrading-FundingCarry'], '證據最強；10/25 已選小資金實作'),
    ('C', '多空比反向（只做空）', [], '要當新假設凍結規則，還沒有監控'),
    ('D', '等狂熱再出手（P6、動能延續）', ['PaperTrading-RegimeMonitor', 'PaperTrading-VolBurstScanner'], '只在費率閘門開時有證據'),
]


def taipei(dt):
    return (dt + timedelta(hours=8)).strftime('%m-%d %H:%M')


def load_json(p, default):
    try:
        return json.load(open(p, encoding='utf-8'))
    except (OSError, ValueError):
        return default


def save_json(p, obj):
    tmp = p + '.tmp'
    json.dump(obj, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def task_exists(name):
    try:
        r = subprocess.run(['schtasks', '/query', '/tn', name], capture_output=True, creationflags=NOWIN, timeout=20)
        return r.returncode == 0
    except Exception:
        return False


# ----------------------------------------------------------------------------------------------- snapshot
def market(bars_path):
    z = np.load(bars_path)
    C, F = z['C'][:, 0].astype(float), z['F'][:, 0].astype(float)   # 欄 0 = BTCUSDT
    ok = np.isfinite(C)
    T = int(np.nonzero(ok)[0].max()) + 1
    C, F = C[:T], F[:T]
    day = 96
    r = np.diff(np.log(np.where(np.isfinite(C), C, np.nan)))
    ann = np.sqrt(365 * day)
    vol7 = float(np.nanstd(r[-7 * day:]) * ann * 100)
    hist = [np.nanstd(r[e - 7 * day:e]) * ann * 100 for e in range(len(r) - 365 * day, len(r), day) if e - 7 * day > 0]
    vmed = float(np.median(hist)) if hist else float('nan')
    ann30 = float(F[-30 * day:].sum() * 365 / 30 * 100)
    return dict(price=float(C[-1]), chg24=float(C[-1] / C[-1 - day] - 1), chg7=float(C[-1] / C[-1 - 7 * day] - 1),
                ann30=ann30, gate_open=ann30 > GATE, vol7=vol7, vol_med=vmed, vol_high=vol7 > vmed,
                last_bar_ms=W0_MS + T * STEP_MS)


def build_snapshot():
    now = datetime.now(timezone.utc)
    traders = load_json(os.path.join(HERE, 'survival_traders.json'), {'traders': []})['traders']
    state = load_json(os.path.join(STATE, 'survival_state.json'), {'challenges': []})
    mk = market(os.path.join(STATE, 'survival_bars.npz'))
    st_age_h = (time.time() - os.path.getmtime(os.path.join(STATE, 'survival_state.json'))) / 3600
    lag_h = (now.timestamp() * 1000 - mk['last_bar_ms']) / 3.6e6
    obj = {t['id']: t['objective'] for t in traders}
    name = {t['id']: t['name'] for t in traders}
    groups = []
    for o, gname, kind, line, exp in GROUPS:
        cs = [c for c in state['challenges'] if obj.get(c['trader']) == o]
        run = [c for c in cs if c['status'] == 'RUNNING']
        done = [c for c in cs if c['status'] != 'RUNNING']
        eq = [c['equity'] if c['status'] in ('SURVIVED', 'TIME_UP') else 0.0 for c in done]
        groups.append(dict(
            id=o, name=gname, kind=kind, line=line, expect=exp,
            running=[dict(trader=c['trader'], tname=name.get(c['trader'], c['trader']), day=c['day'],
                          equity=float(c['equity']), pos=[f"{p['sym'].replace('USDT', '')} {'多' if p['side'] == 'L' else '空'}"
                                                         for p in c.get('open_positions', [])]) for c in run],
            done=dict(n=len(done), survived=sum(c['status'] == 'SURVIVED' for c in done),
                      dead=sum(c['status'] in ('BUST', 'LIQUIDATED') for c in done),
                      mean=float(np.mean(eq)) if eq else None)))
    backups = [dict(code=b, name=n, note=note, tasks={t: task_exists(t) for t in tl}) for b, n, tl, note in BACKUPS]
    return dict(generated_utc=now.strftime('%Y-%m-%d %H:%M'), generated_tw=taipei(now), market=mk,
                monitor=dict(lag_h=lag_h, state_age_h=st_age_h, ok=lag_h < 1 and st_age_h < 1),
                groups=groups, backups=backups,
                decisions=[dict(date='2026-12-28', what='執行檢查（程式會自動跑並發 Telegram）', at=CHECKPOINT_AT.isoformat()),
                           dict(date='2027-03-28', what='事先登記的正式判定（90 個開始日全部滿 10 天）', at=FINAL_DAY.isoformat())])


# ----------------------------------------------------------------------------------------------- text
def days_left(iso):
    d = datetime.fromisoformat(iso) - datetime.now(timezone.utc)
    return max(0, int(np.ceil(d.total_seconds() / 86400)))


def summary_text(s):
    m = s['market']
    L = [f"策略規劃台｜台北 {s['generated_tw']}",
         f"BTC {m['price']:,.0f}（24h {m['chg24']:+.1%}｜7 天 {m['chg7']:+.1%}）",
         f"費率閘門：{'開' if m['gate_open'] else '關'}（30 日年化 {m['ann30']:.1f}%，> {GATE:.0f}% 才開）",
         f"波動：7 日 {m['vol7']:.0f}%，{'高於' if m['vol_high'] else '低於'}一年中位 {m['vol_med']:.0f}%",
         '模擬盤：' + ('正常' if s['monitor']['ok'] else f"⚠ 停擺（最新 K 線落後 {s['monitor']['lag_h']:.1f} 小時）"),
         '', '主案 A：十天挑戰（模擬盤，不下單）']
    for g in s['groups']:
        d = g['done']
        best = max(g['running'], key=lambda c: c['equity'], default=None)
        worst = min(g['running'], key=lambda c: c['equity'], default=None)
        line = f"・{g['name']}：進行中 {len(g['running'])}"
        if best:
            line += f"，最好 {best['equity']:,.0f}／最差 {worst['equity']:,.0f}"
        if d['n']:
            line += f"；已結束 {d['n']}（到目標 {d['survived']}、死亡 {d['dead']}）"
        L.append(line)
    L += ['', '備案：']
    for b in s['backups']:
        st = '、'.join(f"{t}{'在本機' if v else '不在本機'}" for t, v in b['tasks'].items()) or '沒有監控'
        L.append(f"・{b['code']} {b['name']}：{st}")
    nxt = next((d for d in s['decisions'] if datetime.fromisoformat(d['at']) > datetime.now(timezone.utc)), None)
    if nxt:
        L += ['', f"下一個決定：{nxt['date']} {nxt['what']}（{days_left(nxt['at'])} 天後）"]
    return '\n'.join(L)


# ----------------------------------------------------------------------------------------------- html
def e(x):
    return html.escape(str(x))


def live_html(s):
    m, mon = s['market'], s['monitor']
    nxt = next((d for d in s['decisions'] if datetime.fromisoformat(d['at']) > datetime.now(timezone.utc)), s['decisions'][-1])
    lead = (f"市場{'熱' if m['gate_open'] else '冷'}：費率閘門{'開' if m['gate_open'] else '關'}，"
            f"{'備案 D 有證據的時期' if m['gate_open'] else '只有主案 A 在跑'}。"
            f"下一個決定：{nxt['date'][5:].replace('-', '/')} {nxt['what'].split('（')[0]}，剩 {days_left(nxt['at'])} 天。")
    running = sum(len(g['running']) for g in s['groups'])
    done = sum(g['done']['n'] for g in s['groups'])
    kp = [(f"{m['ann30']:.1f}%", f"BTC 費率 30 日年化（> {GATE:.0f}% 開閘）"),
          (f"{m['vol7']:.0f}%", f"BTC 7 日波動（一年中位 {m['vol_med']:.0f}%）"),
          (f"{m['price']:,.0f}", f"BTC（7 天 {m['chg7']:+.1%}）"),
          (f"{running}", f"進行中挑戰（已結束 {done}）")]
    top = (f'<section class="band top"><div class="wrap"><h1>策略規劃台</h1><p class="lead">{e(lead)}</p>'
           f'<div class="kpis">' + ''.join(f'<div class="kpi"><b>{e(a)}</b><span>{e(b)}</span></div>' for a, b in kp) +
           f'</div><p class="mut" style="margin-top:14px">台北 {e(s["generated_tw"])} 更新｜模擬盤'
           f'{"正常" if mon["ok"] else "停擺：最新 K 線落後 %.1f 小時" % mon["lag_h"]}｜全部唯讀、沒有下任何單</p></div></section>')

    blocks = []
    for g in s['groups']:
        d = g['done']
        if g['kind'] == 'ev':
            res = f"已結束 {d['n']} 場，平均 {d['mean']:,.0f}" if d['n'] else '還沒有結束的場次'
        else:
            res = f"已結束 {d['n']} 場，到 4 倍 {d['survived']}" if d['n'] else '還沒有結束的場次'
        tgt = 10000 if g['kind'] == 'ev' else 20000
        rows = ''.join(
            f'<div class="row"><span>{e(c["trader"].split("_")[-1])} {e(c["day"][5:])}</span>'
            f'<span class="bar"><i class="{"neg" if c["equity"] < 5000 else ""}" style="width:{min(100, c["equity"] / tgt * 100):.1f}%"></i>'
            f'<u style="left:{5000 / tgt * 100:.1f}%"></u></span><span class="num">{c["equity"]:,.0f}</span></div>'
            for c in sorted(g['running'], key=lambda c: (c['trader'], c['day'])))
        pos = sorted({p for c in g['running'] for p in c['pos']})
        blocks.append(f'<div class="grp"><h3>{e(g["name"])}</h3><p class="mut">{e(res)}；回測預期 {e(g["expect"])}；'
                      f'持倉中：{e("、".join(pos) or "無")}</p>{rows}</div>')
    chal = (f'<section class="band" id="a"><div class="wrap"><h2>主案 A：十天挑戰進度</h2>'
            f'<p class="mut">每條 = 一場進行中的挑戰，黑線 = 本金 5,000，滿格 = 目標（2 倍型 10,000、4 倍型 20,000）。中途只看不判，正式判定 2027-03-28。</p>'
            f'<div class="grid2">{"".join(blocks)}</div></div></section>')

    brow = ''
    for b in s['backups']:
        if b['tasks']:
            tags = ''.join(f'<span class="tag {"ok" if v else "warn"}">{e(t.split("-", 1)[1])}：{"在本機" if v else "不在本機"}</span> '
                           for t, v in b['tasks'].items())
        else:
            tags = '<span class="tag">沒有監控</span>'
        if b['code'] == 'D':
            tags += f' <span class="tag {"ok" if m["gate_open"] else ""}">閘門{"開" if m["gate_open"] else "關"}</span>'
        brow += f'<tr><td><b>{e(b["code"])}</b> {e(b["name"])}</td><td>{tags}</td><td>{e(b["note"])}</td></tr>'
    dec = ''.join(f'<div><span class="mut">{e(d["date"])}</span><b>剩 {days_left(d["at"])} 天</b>{e(d["what"])}</div>'
                  for d in s['decisions'])
    back = (f'<section class="band pink" id="b"><div class="wrap"><h2>備案與決策日程</h2>'
            f'<div class="scroll"><table class="stack"><thead><tr><th>備案</th><th>現況</th><th>說明</th></tr></thead><tbody>{brow}</tbody></table></div>'
            f'<p style="margin-top:12px">詳細依據見 <code>paper_trading/README.md</code>「12/28 檢查與備案」。</p>'
            f'<div class="steps" style="margin-top:16px">{dec}</div></div></section>')
    return top + chal + back


def signal_html():
    s = load_json(SIGNAL, None)
    if not s:
        return ''
    blocks = sig.now_text(s).split('\n\n')
    body = ''.join(f'<div class="grp"><h3>{e(b.splitlines()[0])}</h3>' + ''.join(f'<p>{e(l)}</p>' for l in b.splitlines()[1:]) + '</div>'
                   for b in blocks[1:-1])
    foot = ''.join(f'<p class="mut">{e(l)}</p>' for l in blocks[-1].splitlines())
    return (f'<section class="band" id="now"><div class="wrap"><h2>{e(blocks[0].splitlines()[0])}</h2>'
            f'<div class="grid2">{body}</div>{foot}</div></section>')


def write_page(s, path, live=True, inline_bt=True):
    tpl = open(os.path.join(HERE, 'planner_template.html'), encoding='utf-8').read()
    bt = open(os.path.join(HERE, 'planner_backtest.json'), encoding='utf-8').read() if inline_bt else ''
    page = tpl.replace('<!--LIVE-->', signal_html() + live_html(s) if live else (
        '<section class="band top"><div class="wrap"><h1>策略規劃台：情境試算</h1>'
        '<p class="lead">即時的市場狀態與模擬盤進度在主機上的儀表板；手機上在 Telegram 傳 /status 就會收到。</p></div></section>'))
    page = page.replace('/*BT*/', bt.replace('</', '<\\/'))
    tmp = path + '.tmp'
    open(tmp, 'w', encoding='utf-8').write(page)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- telegram
def tg(method, **kw):
    tok = os.getenv('TELEGRAM_BOT_TOKEN')
    if not tok:
        return None
    try:
        r = requests.post(f'https://api.telegram.org/bot{tok}/{method}', timeout=30, **kw)
        return r.json()
    except Exception as ex:
        print('telegram', method, 'failed:', type(ex).__name__)   # 不印 ex：網址裡有 bot token
        return None


def send(text):
    cid = os.getenv('TELEGRAM_CHAT_ID')
    if cid:
        tg('sendMessage', data=dict(chat_id=cid, text=text[:4000]))
    print(text)


def send_page():
    cid = os.getenv('TELEGRAM_CHAT_ID')
    if cid and os.path.exists(PAGE):
        with open(PAGE, 'rb') as fh:
            tg('sendDocument', data=dict(chat_id=cid, caption='儀表板（點開看整頁）'),
               files=dict(document=('策略規劃台.html', fh, 'text/html')))


HELP = ('/now　現在能不能進場、多還是空、停損停利放哪\n'
        '想多 BTC　開單前先問：像現在這樣進場歷史上結果如何、停損倉位怎麼放（做空打「想空」）\n'
        '多 BTC 45600　進場後記下這筆：給停損停利，之後停損該移、該出場都會通知（做空打「空」）\n'
        '/pos　自己記的單目前狀況；「平 BTC」= 我自己平倉了\n'
        '/status　十天挑戰模擬盤與儀表板\n'
        '/compare　5R、10R、只做順勢、雙順、雙順＋10R 的背景對照\n'
        '/survival　養蠱各組目前成績對照警戒線（每週一也會自動發）\n'
        '/carry　備案 B：資金費率套息的每週紙上紀錄\n'
        '/crowd　備案 C：散戶多空比擁擠後做空的紀錄\n'
        '/health　各服務是否正常\n\n'
        '不用一直查：BTC、ETH 出現進場訊號會主動通知，之後停損要移、該出場也會通知。')
WANT = re.compile(r'^(?:/check\s*)?(?:想|想要|想做)?\s*(多|空|做多|做空|long|short)\s*([a-z0-9]+)$')
OWN = re.compile(r'^(多|空|做多|做空|long|short)\s*([a-z0-9]+?)\s+([\d,]*\.?\d+)$')


def reply(text):
    """回應一則指令；需要整頁儀表板時回傳 True。"""
    cmd, own, want = text.split('@')[0], OWN.match(text), WANT.match(text)
    if cmd in ('/status', 'status', '狀態'):
        return True
    if cmd in ('/now', 'now', '現在', 'btc', 'eth'):
        s = load_json(SIGNAL, None)
        send(sig.now_text(s, sig.live_prices()) if s else '訊號還沒算好，一分鐘後再試。')
    elif cmd in ('/compare', 'compare', '對照'):
        from signal_compare import OUT, text as compare_text
        send(compare_text(load_json(OUT, None)))
    elif cmd in ('/survival', 'survival', '養蠱'):
        send(survival_text())
    elif cmd in ('/carry', 'carry', '套息'):
        from carry_monitor import OUT as CARRY, text as carry_text
        send(carry_text(load_json(CARRY, None)))
    elif cmd in ('/crowd', 'crowd', '擁擠'):
        from crowd_short_monitor import OUT as CROWD, text as crowd_text
        send(crowd_text(load_json(CROWD, None)))
    elif cmd in ('/health', 'health', '健康'):
        send(health.text())
    elif cmd in ('/pos', 'pos', '持倉', '倉位'):
        import trade_check
        send(trade_check.pos_text())
    elif re.match(r'^(平|平倉|close)\s*[a-z0-9]+$', text):
        import trade_check
        send(trade_check.close_text(re.sub(r'^(平倉|平|close)\s*', '', text)))
    elif want:
        import trade_check
        st = load_json(SIGNAL, None)
        send(trade_check.text(want[2], 1 if want[1] in ('多', '做多', 'long') else -1, st, sig.live_prices() if st else None))
    elif own and float(own[3].replace(',', '')) > 0:
        import trade_check
        send(trade_check.own_text(own[2], 1 if own[1] in ('多', '做多', 'long') else -1, float(own[3].replace(',', '')), load_json(SIGNAL, None)))
    elif text:
        send(HELP)
    return False


# ----------------------------------------------------------------------------------------------- alerts
def alerts(s, ps, notify):
    m, out = s['market'], []
    if 'gate_open' in ps and ps['gate_open'] != m['gate_open']:
        out.append(f"【費率閘門{'打開' if m['gate_open'] else '關閉'}】BTC 資金費率 30 日年化 {m['ann30']:.1f}%"
                   f"（門檻 {GATE:.0f}%）。" + ('研究顯示方向性策略只在這種時期有優勢：備案 D（P6 爆量掃描、動能延續）值得啟動。'
                                             if m['gate_open'] else '備案 D 回到休眠。'))
    ps['gate_open'] = m['gate_open']
    ok = s['monitor']['ok']
    if ps.get('monitor_ok', True) and not ok:
        out.append(f"【模擬盤停擺】最新 K 線落後 {s['monitor']['lag_h']:.1f} 小時。檢查 PaperTrading-Survival 排程和網路。")
    elif not ps.get('monitor_ok', True) and ok:
        out.append('【模擬盤恢復】已追上最新 K 線。')
    ps['monitor_ok'] = ok
    now = datetime.now(timezone.utc)
    if now >= FINAL_DAY and not ps.get('final_reminded'):
        out.append('【今天是正式判定日 2027-03-28】90 個開始日的挑戰都滿 10 天了，照 RESEARCH_FINDINGS.md 事先登記的方法判定。')
        ps['final_reminded'] = True
    for t in out:
        if notify:
            send(t)
        else:
            print(t)


def checkpoint(ps, notify):
    now = datetime.now(timezone.utc)
    if now < CHECKPOINT_AT or ps.get('checkpoint_done'):
        return
    last = ps.get('checkpoint_try')
    if last and now - datetime.fromisoformat(last) < timedelta(hours=1):
        return
    ps['checkpoint_try'] = now.isoformat()
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, 'survival_checkpoint.py'), '--until', CHECKPOINT_UNTIL],
                           cwd=HERE, capture_output=True, text=True, encoding='utf-8', errors='replace',
                           timeout=1200, creationflags=NOWIN,
                           env=dict(os.environ, PYTHONIOENCODING='utf-8'))   # 否則子程序用 cp950 輸出，中文變亂碼
    except Exception as ex:
        print('checkpoint failed to run:', ex)
        return
    out = r.stdout.strip()
    print(out)
    if r.returncode == 2 and '封存檔缺' in out:
        return                                       # 封存檔還沒出，一小時後再試
    ps['checkpoint_done'] = True
    keep = [l for l in out.splitlines() if l.startswith(('[1', '  第', '執行檢查', '還沒驗證', '無法完成'))]
    head = {0: '【12/28 檢查：通過】', 1: '【12/28 檢查：不通過】'}.get(r.returncode, '【12/28 檢查：無法完成】')
    nxt = ('\n下一步：系統可信。要不要用小額真錢量實際滑價，是你自己的決定；備案 B 先確認有沒有在跑。'
           if r.returncode == 0 else '\n下一步：先修好，再看任何結果數字。')
    if notify:
        send(head + '\n' + '\n'.join(keep) + nxt)


def survival_text():
    """養蠱各組已結束場次對照事先登記的警戒線（只報告，不判定）。"""
    import contextlib, io
    import survival_checkpoint as sc
    traders = json.load(open(os.path.join(HERE, 'survival_traders.json'), encoding='utf-8'))['traders']
    state = load_json(os.path.join(STATE, 'survival_state.json'), None)
    if not state:
        return '養蠱還沒有資料。'
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sc.results(state, traders)
    cs = state['challenges']
    run = sum(c['status'] == 'RUNNING' for c in cs)
    rows = [l.strip() for l in buf.getvalue().splitlines() if l.startswith('  ')]
    return ('養蠱（十天生存挑戰）結果警戒：只報告，不判定；正式判定 2027-03-28\n'
            f'已結束 {len(cs) - run} 場、進行中 {run} 場\n' + '\n'.join('・' + r for r in rows))


def survival_weekly(ps, notify):
    """每週一台北 09:00 之後發一次養蠱警戒表。"""
    now = datetime.now(timezone.utc)
    monday = (now - timedelta(days=now.weekday())).replace(hour=1, minute=0, second=0, microsecond=0)
    key = monday.strftime('%Y-%m-%d')
    if now < monday or ps.get('survival_weekly') == key or not notify:
        return
    try:
        t = survival_text()
    except Exception as ex:
        print('survival weekly failed:', type(ex).__name__, ex)
        return
    ps['survival_weekly'] = key
    send('📋 每週報告　' + t)


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true', help='強制重建儀表板')
    ap.add_argument('--no-telegram', action='store_true')
    ap.add_argument('--artifact', metavar='DIR', help='輸出手機用試算器頁 index.html + planner_backtest.json')
    args = ap.parse_args()
    notify = not args.no_telegram

    if args.artifact:
        os.makedirs(args.artifact, exist_ok=True)
        write_page(None, os.path.join(args.artifact, 'index.html'), live=False, inline_bt=False)
        import shutil
        shutil.copy(os.path.join(HERE, 'planner_backtest.json'), args.artifact)
        print('寫入', args.artifact)
        return

    ps = load_json(PSTATE, {})
    health.watch(ps.setdefault('health', {}), send if notify else None, skip=('planner',))   # planner 自己由 signal_live 盯
    st_m = os.path.getmtime(os.path.join(STATE, 'survival_state.json'))
    stale = not os.path.exists(SNAP) or st_m > os.path.getmtime(SNAP) or time.time() - os.path.getmtime(SNAP) > 900
    if args.build or stale:
        s = build_snapshot()
        save_json(SNAP, s)
        write_page(s, PAGE)
        alerts(s, ps, notify)
        if args.build or not notify:
            print(summary_text(s))
    checkpoint(ps, notify)
    survival_weekly(ps, notify)
    try:
        import trade_check
        trade_check.track(send if notify else None)
    except Exception as ex:
        print('own trades failed:', type(ex).__name__)
    save_json(PSTATE, ps)
    if args.build or stale:                          # 背景對照放最後：出錯或抓資料慢都不影響上面的事
        try:
            import signal_compare
            signal_compare.update()
        except Exception as ex:
            print('signal_compare failed:', type(ex).__name__, ex)


if __name__ == '__main__':
    main()
