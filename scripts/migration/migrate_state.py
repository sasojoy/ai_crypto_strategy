"""Pack, unpack and verify the monitors' state folders when moving to a new machine.

See MIGRATION.md for the full procedure. Standard library only, so it runs on the
new machine before the venv exists (any Python 3.8+ works; the monitors need 3.12).

    python scripts/migration/migrate_state.py pack [--out FILE.zip] [--force]
        Old machine, AFTER the scheduled tasks are stopped. Zips the state folders
        unchanged, with a MANIFEST.json of every file's size and SHA-256, then
        re-reads the zip to confirm every entry matches.

    python scripts/migration/migrate_state.py unpack FILE.zip [--force]
        New machine. Checks the zip against its manifest, extracts into the repo
        root, then runs `verify`. Refuses to overwrite a different existing file
        unless --force.

    python scripts/migration/migrate_state.py verify FILE.zip
        Compares the files on disk with the manifest. Exit code 0 = identical.

    python scripts/migration/migrate_state.py check-env
        Reports which .env keys are set or empty, never their values.

The .env file is deliberately NOT packed: copy it separately and never commit it.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FOLDERS = ['live_trading/state', 'paper_trading/state', 'data/forward']
MANIFEST = 'MIGRATION_MANIFEST.json'
SKIP_DIRS = {'__pycache__'}
HEARTBEAT = 'live_trading/state/ws_detector_heartbeat.txt'
HEARTBEAT_FRESH_SECONDS = 180  # watchdog's own "alive" window

REQUIRED_KEYS = ['TELEGRAM_BOT_TOKEN', 'TELEGRAM_CHAT_ID',
                 'BINANCE_TESTNET_API_KEY', 'BINANCE_TESTNET_API_SECRET']
OPTIONAL_KEYS = ['FUNDING_CARRY_MODE', 'FUNDING_CARRY_CAPITAL_USDT',
                 'BINANCE_API_KEY', 'BINANCE_API_SECRET', 'DEADMAN_PING_URL', 'TRADING_MODE']
LIVE_CARRY_KEYS = ['FUNDING_CARRY_CAPITAL_USDT', 'BINANCE_API_KEY', 'BINANCE_API_SECRET']


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def collect_files():
    """Relative (forward-slash) paths of every file under FOLDERS."""
    out = []
    for folder in FOLDERS:
        base = os.path.join(ROOT, *folder.split('/'))
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                out.append(os.path.relpath(full, ROOT).replace(os.sep, '/'))
    return out


def running_signs(files):
    """Reasons to think a monitor is still writing to the state folders."""
    signs = [f'lock file present: {p}' for p in files if p.endswith('.lock')]
    hb = os.path.join(ROOT, *HEARTBEAT.split('/'))
    if os.path.exists(hb):
        age = dt.datetime.now().timestamp() - os.path.getmtime(hb)
        if age < HEARTBEAT_FRESH_SECONDS:
            signs.append(f'WS detector heartbeat is only {age:.0f}s old (daemon still running?)')
    return signs


def cmd_pack(args):
    files = collect_files()
    if not files:
        sys.exit('No files found under ' + ', '.join(FOLDERS))
    signs = running_signs(files)
    if signs:
        print('Looks like monitors are still running:')
        for s in signs:
            print('  - ' + s)
        if not args.force:
            sys.exit('Stop and disable the scheduled tasks first (see MIGRATION.md step 2), '
                     'or pass --force if you are sure.')
    files = [p for p in files if not p.endswith('.lock')]  # a lock never belongs on the new machine

    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%MZ')
    out = os.path.abspath(args.out or os.path.join(ROOT, f'state_migration_{stamp}.zip'))
    entries = []
    for p in files:
        full = os.path.join(ROOT, *p.split('/'))
        entries.append({'path': p, 'size': os.path.getsize(full), 'sha256': sha256_file(full)})
    manifest = {'created_utc': stamp, 'folders': FOLDERS,
                'present_folders': sorted({f for f in FOLDERS if any(e['path'].startswith(f + '/') for e in entries)}),
                'files': entries}

    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for e in entries:
            z.write(os.path.join(ROOT, *e['path'].split('/')), e['path'])
        z.writestr(MANIFEST, json.dumps(manifest, indent=1))

    problems = check_zip(out)
    if problems:
        for p in problems:
            print('  - ' + p)
        sys.exit('Zip does not match the files it was made from; do not use it.')
    for f in FOLDERS:
        n = sum(1 for e in entries if e['path'].startswith(f + '/'))
        size = sum(e['size'] for e in entries if e['path'].startswith(f + '/'))
        print(f'{f:22s} {n:5d} files {size / 1e6:9.2f} MB' + ('' if n else '   (missing on this machine)'))
    print(f'\nWrote {out}\nAll {len(entries)} files re-read from the zip and match their SHA-256.')


def read_manifest(z):
    try:
        return json.loads(z.read(MANIFEST))
    except KeyError:
        sys.exit(f'{MANIFEST} not found in the zip: was it made by this script?')


def safe_path(p):
    parts = p.split('/')
    return (any(p.startswith(f + '/') for f in FOLDERS) and '..' not in parts
            and not os.path.isabs(p) and ':' not in p)


def check_zip(zip_path):
    problems = []
    with zipfile.ZipFile(zip_path) as z:
        manifest = read_manifest(z)
        names = set(z.namelist())
        for e in manifest['files']:
            if not safe_path(e['path']):
                problems.append(f'unsafe path in manifest: {e["path"]}')
                continue
            if e['path'] not in names:
                problems.append(f'missing from zip: {e["path"]}')
                continue
            data = z.read(e['path'])
            if len(data) != e['size'] or hashlib.sha256(data).hexdigest() != e['sha256']:
                problems.append(f'corrupt in zip: {e["path"]}')
    return problems


def compare_disk(manifest):
    missing, changed = [], []
    for e in manifest['files']:
        full = os.path.join(ROOT, *e['path'].split('/'))
        if not os.path.exists(full):
            missing.append(e['path'])
        elif os.path.getsize(full) != e['size'] or sha256_file(full) != e['sha256']:
            changed.append(e['path'])
    known = {e['path'] for e in manifest['files']}
    extra = [p for p in collect_files() if p not in known]
    return missing, changed, extra


def cmd_verify(args):
    with zipfile.ZipFile(args.zip) as z:
        manifest = read_manifest(z)
    missing, changed, extra = compare_disk(manifest)
    for p in missing:
        print('MISSING  ' + p)
    for p in changed:
        print('DIFFERS  ' + p)
    for p in extra:
        print('extra    ' + p + '  (not in the zip; written since, or new on this machine)')
    n = len(manifest['files'])
    if missing or changed:
        sys.exit(f'\nFAIL: {len(missing)} missing, {len(changed)} different, of {n} files.')
    print(f'\nOK: all {n} files from {manifest["created_utc"]} are on disk, byte-identical.')
    for f in manifest['folders']:
        if f not in manifest.get('present_folders', manifest['folders']):
            print(f'Note: {f} did not exist on the old machine.')


def cmd_unpack(args):
    problems = check_zip(args.zip)
    if problems:
        for p in problems:
            print('  - ' + p)
        sys.exit('Zip failed its own manifest check; copy it again.')
    with zipfile.ZipFile(args.zip) as z:
        manifest = read_manifest(z)
        _, changed, _ = compare_disk(manifest)
        if changed and not args.force:
            for p in changed:
                print('would overwrite a different file: ' + p)
            sys.exit('Refusing to overwrite. Move those files aside, or pass --force.')
        for e in manifest['files']:
            target = os.path.join(ROOT, *e['path'].split('/'))
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, 'wb') as f:
                f.write(z.read(e['path']))
    print(f'Extracted {len(manifest["files"])} files into {ROOT}\n')
    cmd_verify(args)


def parse_env(path):
    values = {}
    with open(path, encoding='utf-8-sig') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            if k.startswith('export '):
                k = k[len('export '):].strip()
            values[k] = v.strip().strip('"').strip("'")
    return values


def cmd_check_env(args):
    path = os.path.join(ROOT, '.env')
    if not os.path.exists(path):
        sys.exit(f'No .env at {path}. Copy it from the old machine (see MIGRATION.md).')
    values = parse_env(path)
    bad = False
    for k in REQUIRED_KEYS + OPTIONAL_KEYS:
        state = 'set' if values.get(k) else ('EMPTY' if k in values else 'absent')
        flag = ''
        if k in REQUIRED_KEYS and state != 'set':
            flag, bad = '  <-- required', True
        print(f'{k:28s} {state}{flag}')
    mode = values.get('FUNDING_CARRY_MODE', 'dry').lower()
    print(f'\nFUNDING_CARRY_MODE = {mode}')
    if mode == 'live':
        missing = [k for k in LIVE_CARRY_KEYS if not values.get(k)]
        if missing:
            bad = True
            print('live mode needs: ' + ', '.join(missing))
        print('live mode places MAINNET orders: make sure the old machine can no longer run '
              'LiveTrading-FundingCarry, and that an IP-restricted key allows this machine.')
    if bad:
        sys.exit(1)
    print('OK')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pack'); p.add_argument('--out'); p.add_argument('--force', action='store_true')
    p.set_defaults(func=cmd_pack)
    p = sub.add_parser('unpack'); p.add_argument('zip'); p.add_argument('--force', action='store_true')
    p.set_defaults(func=cmd_unpack)
    p = sub.add_parser('verify'); p.add_argument('zip'); p.set_defaults(func=cmd_verify)
    p = sub.add_parser('check-env'); p.set_defaults(func=cmd_check_env)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
