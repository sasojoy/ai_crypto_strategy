"""
服務健康檢查（唯讀）：看每個服務固定會更新的那個檔案多久沒動。
  /health 指令印出全部；planner.py 每分鐘呼叫 watch()，某個服務「過期」而且持續一段時間才發一次提醒，恢復時再發一次。
  planner 自己停了沒人能替它發，所以由常駐的 signal_live.py 另外盯 planner（兩支互相看）。
過期後還要「持續」一段時間才提醒：剛開機時檔案一定是舊的，要給各排程補跑的時間，避免每次開機都誤報。
"""
import os, time

STATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'state')
# key, 名稱, 檔案, 幾秒沒更新算過期, 過期後持續幾秒才提醒, 排程名稱, 停了的後果
CHECKS = [
    ('live',    '即時訊號',       'live_heartbeat.json',  300,       120,  'PaperTrading-SignalLive', '不會有進場通知，指令也不會回'),
    ('planner', 'Planner',        'planner_state.json',   300,       180,  'PaperTrading-Planner',    '儀表板、背景對照、決策提醒都不會更新'),
    ('bars',    '行情更新',       'survival_bars.npz',    20 * 60,   600,  'PaperTrading-Survival',   '模擬盤和 50 幣資料停在舊的時間'),
    ('compare', '背景對照',       'signal_compare.json',  25 * 60,   600,  'PaperTrading-Planner',    '/compare 的數字不會更新'),
    ('crowd',   '備案 C 每日監控', 'crowd_short.json',     26 * 3600, 3600, 'PaperTrading-CrowdShort', '當天的擁擠做空訊號沒有記錄'),
    ('carry',   '備案 B 每日更新', 'carry.json',           26 * 3600, 3600, 'PaperTrading-Carry', '套息的每週換倉與紀錄沒有更新'),
]


def ago(s):
    return '沒有檔案' if s is None else f'{s:.0f} 秒前' if s < 90 else f'{s / 60:.0f} 分鐘前' if s < 5400 else f'{s / 3600:.1f} 小時前'


def status(now=None):
    now, out = now or time.time(), []
    for key, name, f, limit, hold, task, effect in CHECKS:
        p = os.path.join(STATE, f)
        age = now - os.path.getmtime(p) if os.path.exists(p) else None
        out.append(dict(key=key, name=name, age=age, ok=age is not None and age <= limit, hold=hold, task=task, effect=effect))
    return out


def text():
    L = ['服務狀態（台北 %s）' % time.strftime('%m/%d %H:%M', time.gmtime(time.time() + 8 * 3600))]
    for c in status():
        L.append(f"{'✅' if c['ok'] else '⚠'} {c['name']}：{ago(c['age'])}更新" + ('' if c['ok'] else f"（{c['effect']}；檢查排程 {c['task']}）"))
    L.append('任何一項停擺會主動通知，恢復也會通知。')
    return '\n'.join(L)


def watch(mem, send, only=None, skip=()):
    """mem: 會被保存的 dict（記每項從什麼時候開始過期、有沒有提醒過）。send 為 None 時只更新 mem。"""
    now = time.time()
    bad, told = mem.setdefault('since', {}), mem.setdefault('told', {})
    for c in status(now):
        k = c['key']
        if (only and k not in only) or k in skip:
            continue
        if c['ok']:
            bad.pop(k, None)
            if told.pop(k, None) and send:
                send(f"✅ {c['name']}恢復了。")
            continue
        bad.setdefault(k, now)
        if now - bad[k] >= c['hold'] and not told.get(k):
            told[k] = True
            if send:
                send(f"⚠ {c['name']}停了（{ago(c['age'])}更新）：{c['effect']}。檢查排程 {c['task']}，或傳 /health 看全部。")


if __name__ == '__main__':
    print(text())
