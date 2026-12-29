# NEW machine, step 7 of MIGRATION.md. Run from an ELEVATED (Administrator)
# PowerShell, after the venv, .env and state folders are in place:
#
#   & .\scripts\migration\import_tasks.ps1            # dry run: shows what it would register
#   & .\scripts\migration\import_tasks.ps1 -Apply     # registers the tasks
#
# Reads <repo>\migration_tasks\ (copied over from the old machine, made by
# export_tasks.ps1). For each task XML it:
#   - replaces the old repo path with this repo's path (case-insensitive),
#   - drops the old machine's user from <Principal> and points any at-logon
#     trigger (LiveTrading-WsEntryDetector) at the current user,
#   - checks that the program it runs now exists,
#   - registers it for the current user (-Force overwrites a same-named task),
#   - leaves it Disabled if it was Disabled on the old machine.
# Tasks are registered but not started; they start on their own triggers.

param([switch]$Apply)
$ErrorActionPreference = 'Stop'

$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$dir = Join-Path $root 'migration_tasks'
if (-not (Test-Path (Join-Path $dir 'tasks.csv'))) { throw "No $dir\tasks.csv: copy migration_tasks\ from the old machine first." }
$oldRoot = (Get-Content (Join-Path $dir 'old_root.txt') -Raw).Trim()
$user = "$env:USERDOMAIN\$env:USERNAME"
$rows = Import-Csv (Join-Path $dir 'tasks.csv')

Write-Host "old root = $oldRoot"
Write-Host "new root = $root"
Write-Host "user     = $user"
Write-Host ($(if ($Apply) { 'Mode: APPLY' } else { 'Mode: dry run (add -Apply to register)' }))
Write-Host ''

$problems = 0
foreach ($r in $rows) {
    $xmlPath = Join-Path $dir "$($r.TaskName).xml"
    $xml = Get-Content $xmlPath -Raw
    $xml = $xml -replace [regex]::Escape($oldRoot), $root.Replace('$', '$$')
    # Old machine's user/SID would not resolve here.
    $xml = $xml -replace '(?s)(<Principal[^>]*>.*?)<UserId>[^<]*</UserId>', '$1'
    $xml = $xml -replace '(?s)(<LogonTrigger>.*?<UserId>)[^<]*(</UserId>)', ('${1}' + $user.Replace('$', '$$') + '${2}')
    $xml = $xml -replace '(?s)<Author>[^<]*</Author>', ''

    $exe = ([regex]::Match($xml, '<Command>([^<]*)</Command>')).Groups[1].Value.Trim('"')
    $wd = ([regex]::Match($xml, '<WorkingDirectory>([^<]*)</WorkingDirectory>')).Groups[1].Value
    $ok = $true
    if ($exe -and -not (Test-Path $exe)) { Write-Warning "$($r.TaskName): program not found: $exe"; $ok = $false }
    if ($wd -and -not (Test-Path $wd)) { Write-Warning "$($r.TaskName): working dir not found: $wd"; $ok = $false }
    if (-not $ok) { $problems++; continue }

    Write-Host ("{0,-34} {1,-9} {2} {3}" -f $r.TaskName, $r.State, (Split-Path $exe -Leaf), $r.Arguments)
    if ($Apply) {
        Register-ScheduledTask -TaskName $r.TaskName -Xml $xml -User $user -Force | Out-Null
        if ($r.State -eq 'Disabled') { Disable-ScheduledTask -TaskName $r.TaskName | Out-Null }
    }
}

Write-Host ''
if ($problems) { Write-Warning "$problems task(s) skipped: fix the paths above (venv missing? repo in a different place?) and run again." }
if ($Apply) {
    Get-ScheduledTask | Where-Object { $_.TaskName -like 'PaperTrading-*' -or $_.TaskName -like 'LiveTrading-*' } |
        Sort-Object TaskName | Format-Table TaskName, State -AutoSize
}
