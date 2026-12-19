# 搬家：把監控程式移到另一台 Windows 電腦

這份文件說明怎麼把 Telegram 通知、模擬盤監控、testnet v7、K1 資金費率執行器、看門狗，從現在這台電腦完整搬到另一台，**不讓任何紀錄中斷或重置**。

一句話版本：新電腦先裝好（舊的照跑）→ 舊電腦匯出排程、停掉、打包狀態 → 新電腦解包、驗證、匯入排程 → 跑健康檢查。

## 要搬什麼

| 項目 | 怎麼搬 | 備註 |
|---|---|---|
| 程式碼 | `git clone`，切到 `paper-trading-monitors` 分支 | 不要整個資料夾複製 |
| `.env`（金鑰） | 手動複製（USB 隨身碟、自己的雲端硬碟） | **絕不 commit、不貼到聊天或 email**。欄位見 `.env.example` |
| 狀態資料夾 `live_trading/state`、`paper_trading/state`、`data/forward` | `scripts/migration/migrate_state.py` 打包成 zip，**內容原封不動** | 這三個資料夾就是全部的交易紀錄、部位、冷卻時間、前瞻追蹤資料，都不在 git 裡 |
| `scripts/` 底下沒進 git 的檔案（研究 CSV 等） | 同一個 zip，`pack` 會自動把 git 沒追蹤的檔案一起帶走 | 已 commit 的程式由 git clone 帶過去 |
| 還沒 commit／push 的程式修改 | 在舊電腦 commit 並 push（見 A0） | zip 不帶程式碼修改，避免蓋掉新電腦的乾淨版本 |
| 排程工作（所有 `PaperTrading-*`、`LiveTrading-*`） | `export_tasks.ps1` 匯出 XML → `import_tasks.ps1` 匯入 | 連**已暫停**的也要搬：看門狗對「不存在」的任務會每 15 分鐘發警報 |
| `venv` | **不要複製**，在新電腦重建 | venv 裡寫死了舊電腦的路徑 |

其他不在 git 的檔案（例如 `trading_data/`、`data/backtest_cache/`）`pack` 不會帶；A0 的 `inventory` 會列出來，需要的就手動複製。

不用搬：`logs/`、`__pycache__`、任何 `*.lock` 檔（打包腳本會自動略過鎖檔）。`data/backtest_cache/` 只有重新校準 `thresholds.json` 時才需要，要搬就另外複製。

## 0. 挑時間

- **避開週一 07:30～09:30（台北）**：`LiveTrading-FundingCarry` 在 08:05 換倉，`PaperTrading-ForwardReport` 在 09:00。
- 停機期間：v7 模擬盤和 WS 偵測器會漏掉訊號；testnet 的持倉在交易所上仍有 SL/TP 單保護，但沒有人在檢查與修補。所以**先把新電腦裝好再停舊的**，停機盡量控制在 30 分鐘內。
- 看門狗在新電腦第一次執行時，會把這段停機時間記錄並通知一次，這是正常的。

## A. 新電腦先準備（舊電腦照常運作）

**A0. 在舊電腦盤點「git 沒有的東西」並把程式推上去**

先讓舊電腦拿到這些搬家腳本（PR 合併進 `paper-trading-monitors` 之後）：

```powershell
cd C:\path\to\ai_crypto_strategy          # 舊電腦的 repo 位置
git status                                  # 有改過的程式先 commit（見下面）
git pull origin paper-trading-monitors
venv\Scripts\python.exe scripts\migration\migrate_state.py inventory -v
```

`inventory` 只讀不寫，會列出：

- 每個資料夾裡**不在 git 的檔案**有幾個、多大，以及 `pack` 會不會帶走（`yes`／`NO`）。標 `NO` 的（`.env` 一定在裡面，這是故意的）要自己決定要不要手動複製。
- **還沒 push 的 commit**：執行 `git push`。
- **改過但還沒 commit 的程式**：檢查後 `git add <檔案>`、`git commit -m "..."`、`git push`。不要把 CSV 等資料硬塞進 git，它們由 `pack` 帶走就好。

**A1. 在舊電腦匯出排程和套件版本**（唯讀，不會停掉任何東西）

```powershell
cd C:\path\to\ai_crypto_strategy          # 舊電腦的 repo 位置
& .\scripts\migration\export_tasks.ps1
venv\Scripts\pip freeze > migration_tasks\pip_freeze.txt
```

這會產生 `migration_tasks\`（每個任務一個 XML、`tasks.csv`、`old_root.txt`、`pip_freeze.txt`）。**一定要在 B2 停用任務之前做**，否則匯出的每個任務都會是「已停用」。把整個 `migration_tasks\` 複製到新電腦。

**A2. 安裝 Python 3.12**

從 python.org 安裝 Python 3.12（64 位元，勾選 py launcher）。`Dockerfile` 用的就是 3.12；`pandas>=3.0` 至少要 3.11。

```powershell
py -3.12 --version
```

**A3. 取得程式碼、建立 venv**

```powershell
git clone https://github.com/sasojoy/ai_crypto_strategy.git
cd ai_crypto_strategy
git checkout paper-trading-monitors
# 把 A1 的 migration_tasks\ 放到這裡（repo 根目錄）

py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\pip install --find-links wheels -r migration_tasks\pip_freeze.txt
```

用舊電腦的 `pip_freeze.txt` 而不是 `requirements.txt`，是為了讓 ccxt 等套件**版本完全一樣**：`live_trading/README.md` 記錄的條件單（algoOrder）行為是在特定 ccxt 版本上驗證的。如果 freeze 裡有套件裝不起來，改用 `venv\Scripts\pip install --find-links wheels -r requirements.txt`，再手動把 `ccxt` 裝成和 freeze 相同的版本。

確認關鍵套件：

```powershell
venv\Scripts\python.exe -c "import ccxt, ccxt.pro, pandas, pandas_ta, scipy, dotenv, requests; print('ccxt', ccxt.__version__)"
```

**A4. 放好 `.env` 並檢查**

把舊電腦 repo 根目錄的 `.env` 複製到新電腦 repo 根目錄（和 `requirements.txt` 同一層）。如果要重新填，就複製 `.env.example` 成 `.env` 再填值。

```powershell
venv\Scripts\python.exe scripts\migration\migrate_state.py check-env
```

這只會顯示每個欄位是「set / EMPTY / absent」，不會印出值。變數說明：

| 變數 | 用途 | 必填 |
|---|---|---|
| `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID` | 所有通知 | 是 |
| `BINANCE_TESTNET_API_KEY`、`BINANCE_TESTNET_API_SECRET` | testnet v7（`live_v7.py`、`ws_entry_detector.py`、`health_check.py`） | 是 |
| `FUNDING_CARRY_MODE` | K1 執行器：`dry`（預設，只記錄）或 `live`（**主網真單**） | 否 |
| `FUNDING_CARRY_CAPITAL_USDT` | K1 的總名目金額，`live` 時必填 | `live` 時 |
| `BINANCE_API_KEY`、`BINANCE_API_SECRET` | 主網金鑰，只有 `FUNDING_CARRY_MODE=live` 會讀 | `live` 時 |
| `DEADMAN_PING_URL` | 看門狗每次執行都會 GET 的網址（例如 healthchecks.io） | 否 |

**A5. 唯讀連線測試**（不下單、不動狀態）

```powershell
venv\Scripts\python.exe live_trading\test_connection.py
venv\Scripts\python.exe -c "from src.notifier import send_telegram_msg; send_telegram_msg('新電腦測試訊息')"
```

**A6. 主網金鑰有綁 IP 的話**（`FUNDING_CARRY_MODE=live` 才需要）：先到 Binance 把新電腦的對外 IP 加進白名單。

**A7. 電源設定**：電腦睡眠時排程不會執行。插電時關閉睡眠：`powercfg /change standby-timeout-ac 0`。

## B. 舊電腦停下來並打包

**B1. 記錄停機前的狀態**

```powershell
cd live_trading; ..\venv\Scripts\python.exe health_check.py; cd ..
```

**B2. 停用並停止所有任務**（看門狗也一起停，它才不會把東西又啟動）

```powershell
Get-ScheduledTask | Where-Object { $_.TaskName -like 'PaperTrading-*' -or $_.TaskName -like 'LiveTrading-*' } | ForEach-Object {
    Disable-ScheduledTask -TaskName $_.TaskName | Out-Null
    Stop-ScheduledTask -TaskName $_.TaskName -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 60
Get-Process python, pythonw -ErrorAction SilentlyContinue | Select-Object Id, ProcessName, StartTime
```

如果還看得到這個專案的 `pythonw`（通常是 WS 偵測器），用 `Stop-Process -Id <Id>` 停掉。

**B3. 打包狀態資料夾**

```powershell
venv\Scripts\python.exe scripts\migration\migrate_state.py pack
```

- 打包內容：三個狀態資料夾的全部檔案，加上 `scripts/` 底下所有 git 沒追蹤的檔案。
- 會在 repo 根目錄產生 `state_migration_<時間>.zip`，內含每個檔案的 SHA-256 清單，寫完後會重新讀一次 zip 逐檔比對。
- 如果看到鎖檔（`*.lock`）或 WS 心跳檔還很新（3 分鐘內），代表還有程式在寫，它會拒絕打包。回到 B2 確認都停了。（確定沒在跑才用 `--force`。）
- `.env` **不會**被打包。

**B4. 複製到新電腦**：把 zip 放到新電腦的 repo 根目錄。

舊電腦上的任務**保持停用，不要刪**，當作退路（見 D）。**絕對不要兩台同時跑**：Telegram 會重複、testnet 會重複下單；`FUNDING_CARRY_MODE=live` 時，兩台各自換倉等於主網重複下單。

## C. 新電腦接手

**C1. 解包並驗證**

```powershell
venv\Scripts\python.exe scripts\migration\migrate_state.py unpack state_migration_<時間>.zip
```

它會先檢查 zip 本身，再解壓到 repo 根目錄，最後逐檔比對 SHA-256。最後一行必須是 `OK: all N files ... byte-identical`。如果目標位置已有不同內容的檔案，它會拒絕覆蓋（確認是要覆蓋才加 `--force`）。之後任何時候都可以再跑一次 `verify <zip>` 檢查。

**C2. 手動跑一輪**（在註冊排程之前）

```powershell
venv\Scripts\python.exe live_trading\live_funding_carry.py --status
cd paper_trading; ..\venv\Scripts\python.exe momentum_monitor_v7.py; cd ..
cd live_trading;  ..\venv\Scripts\python.exe live_v7.py; cd ..
```

先確認 `paper_trading\state\momentum_v7_state.json` 和 `live_trading\state\live_v7_state.json` 都在（C1 的 verify 已逐檔比對過）；**如果不在，程式會從零開始新的紀錄**，先停下來檢查 C1。`live_v7.py` 就是平常每分鐘跑的對帳（會檢查並修補 testnet 的 SL/TP 單）。

**C3. 匯入排程**（用「以系統管理員身分執行」的 PowerShell）

```powershell
cd C:\path\to\ai_crypto_strategy           # 新電腦的 repo 位置
& .\scripts\migration\import_tasks.ps1          # 先看它要註冊什麼
& .\scripts\migration\import_tasks.ps1 -Apply   # 真的註冊
```

它會把 XML 裡舊電腦的 repo 路徑換成新路徑、把使用者換成目前登入的帳號、確認每個任務要執行的程式存在，然後註冊；在舊電腦是停用狀態的任務（例如暫停中的 v1～v6、v8）會維持停用。如果某個任務被略過，通常是舊電腦用的 python 不在 repo 的 `venv` 裡，照警告修正路徑後重跑。

> 這兩支 PowerShell 腳本沒辦法在 Windows 以外的環境實測。如果 `import_tasks.ps1` 出錯，改用手動註冊：`paper_trading/README.md` 的「Scheduling」、`live_trading/README.md`（`register_ws_task.ps1` 和 FundingCarry 那段），並對照下面的任務表和 `migration_tasks\tasks.csv`。

**C4. 啟動常駐程式**

匯入只註冊、不啟動。WS 偵測器的觸發條件是「登入時」，所以現在手動啟動一次：

```powershell
Start-ScheduledTask -TaskName LiveTrading-WsEntryDetector
Start-ScheduledTask -TaskName PaperTrading-Watchdog
```

**C5. 約 20 分鐘後做健康檢查**

```powershell
cd live_trading; ..\venv\Scripts\python.exe health_check.py
```

結束代碼 0 就是一切正常。也確認 Telegram 有收到訊息。下一個週一早上再確認一次 `LiveTrading-FundingCarry` 有執行（`--status`）。

## D. 退路

新電腦有問題要退回舊電腦時：

1. 新電腦：停用所有 `PaperTrading-*`、`LiveTrading-*` 任務（同 B2）。
2. 如果新電腦已經跑過、狀態有更新：在新電腦 `pack`，到舊電腦 `unpack --force`，把最新狀態帶回去。
3. 舊電腦：只重新啟用 `migration_tasks\tasks.csv` 裡 `State` 不是 `Disabled` 的任務（`Enable-ScheduledTask -TaskName <名稱>`）。

## 任務一覽（截至本文件撰寫時，以 `tasks.csv` 為準）

| 任務 | 頻率 | 執行 | 工作目錄 |
|---|---|---|---|
| `PaperTrading-MomentumV7` | 每 5 分鐘 | `momentum_monitor_v7.py` | `paper_trading` |
| `PaperTrading-Funding` | 每小時 :01 | `funding_monitor.py` | `paper_trading` |
| `PaperTrading-ThresholdReport` | 每小時 | `threshold_report.py` | `paper_trading` |
| `PaperTrading-Watchdog` | 每 15 分鐘 | `watchdog.py` | `paper_trading` |
| `PaperTrading-RegimeMonitor` | 每天 09:05 | `scripts\regime_monitor.py` | repo 根目錄 |
| `PaperTrading-VolBurstScanner` | 每小時 :06 | `scripts\vol_burst_scanner.py` | repo 根目錄 |
| `PaperTrading-ForwardReport` | 每週一 09:00 | `scripts\forward_weekly_report.py` | repo 根目錄 |
| `LiveTrading-V7Testnet` | 每 1 分鐘 | `live_v7.py` | `live_trading` |
| `LiveTrading-WsEntryDetector` | 登入時（常駐） | `ws_entry_detector.py` | `live_trading` |
| `LiveTrading-FundingCarry` | 每週一 08:05 | `live_trading\live_funding_carry.py` | repo 根目錄 |
| `PaperTrading-MomentumV1`～`V6`、`V8` | 暫停中（停用） | `momentum_monitor*.py` | `paper_trading` |

全部使用 `venv\Scripts\pythonw.exe`，並設定 `-AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew`（用 XML 匯入會自動保留）。
