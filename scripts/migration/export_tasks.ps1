# OLD machine, step 1 of MIGRATION.md. Read-only: changes no task.
#
# Exports every PaperTrading-* and LiveTrading-* scheduled task (enabled AND
# paused ones: the watchdog alerts about any task in its list that does not
# exist, so the paused ones must be recreated as paused) to
#   <repo>\migration_tasks\<TaskName>.xml
# plus tasks.csv (name, state, command, arguments, working dir) and
# old_root.txt (this repo's path, so import_tasks.ps1 can rewrite it).
# migration_tasks\ is gitignored.
#
# Run from any PowerShell:   & .\scripts\migration\export_tasks.ps1

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$out = Join-Path $root 'migration_tasks'
New-Item -ItemType Directory -Force -Path $out | Out-Null

$tasks = Get-ScheduledTask | Where-Object { $_.TaskName -like 'PaperTrading-*' -or $_.TaskName -like 'LiveTrading-*' } |
    Sort-Object TaskName
if (-not $tasks) { throw 'No PaperTrading-* / LiveTrading-* tasks found on this machine.' }

$rows = foreach ($t in $tasks) {
    Export-ScheduledTask -TaskName $t.TaskName -TaskPath $t.TaskPath |
        Out-File -FilePath (Join-Path $out "$($t.TaskName).xml") -Encoding unicode
    $a = $t.Actions | Select-Object -First 1
    [pscustomobject]@{
        TaskName         = $t.TaskName
        State            = [string]$t.State
        Execute          = $a.Execute
        Arguments        = $a.Arguments
        WorkingDirectory = $a.WorkingDirectory
    }
}
$rows | Export-Csv -Path (Join-Path $out 'tasks.csv') -NoTypeInformation -Encoding UTF8
Set-Content -Path (Join-Path $out 'old_root.txt') -Value $root -Encoding UTF8

$rows | Format-Table TaskName, State, Arguments -AutoSize
Write-Host "Exported $($rows.Count) tasks to $out"
Write-Host "Old repo root recorded as: $root"
