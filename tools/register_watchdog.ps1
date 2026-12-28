<#
Registers watchdog.bat with Windows Task Scheduler, to run every 10 minutes.

    powershell -ExecutionPolicy Bypass -File tools\register_watchdog.ps1

The watchdog restarts the crawler when nothing has been fetched recently, so it
has to run unattended, on a laptop, unplugged. Task Scheduler's defaults defeat
that, and each setting below overrides one of them:

  -AllowStartIfOnBatteries     the default (DisallowStartIfOnBatteries = True)
                               never starts the task on battery
  -DontStopIfGoingOnBatteries  the default kills a running task when the charger
                               comes out
  -ExecutionTimeLimit zero     the default stops a task after three days;
                               TimeSpan.Zero means no limit
  -StartWhenAvailable          runs a missed trigger once the machine is back

Re-running replaces the task (-Force). Remove it with:
    Unregister-ScheduledTask -TaskName "valwr watchdog" -Confirm:$false
#>

$ErrorActionPreference = 'Stop'

# watchdog.bat sits in the repo root, one directory above this script.
$repo = Split-Path -Parent $PSScriptRoot
$bat  = Join-Path $repo 'watchdog.bat'
if (-not (Test-Path $bat)) { throw "watchdog.bat not found at $bat" }

$action  = New-ScheduledTaskAction -Execute $bat -WorkingDirectory $repo
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date) `
    -RepetitionInterval (New-TimeSpan -Minutes 10)
$settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable

Register-ScheduledTask -TaskName 'valwr watchdog' -Action $action `
    -Trigger $trigger -Settings $settings -Force
