<#
Install the collector into the private store and register the Windows scheduled task that runs it.

    powershell -NoProfile -ExecutionPolicy Bypass -File setup_task.ps1 -Store <private folder> -Python <path to python.exe> -SourceCommit <commit>

What it does, and nothing else:
  1. Copies collect.py into <Store>\collector\ and records its hash and the commit it came from in install.json.
     The task runs that copy, so the code that collects stays the same whatever happens to the repository.
  2. Registers one task for the current user, without administrator rights and without storing a password.
     It runs only while this user is signed in.

When it runs:
  - every day at the times in -Times (Boston time is this computer's time zone)
  - when the user signs in
  - as soon as possible after a scheduled time that was missed because the computer was asleep or off
  The collector itself decides whether there is anything new, so extra runs cost one small request each.

To remove it: remove_task.ps1, or delete the task "Boston311 daily City file" in Task Scheduler.
#>
param(
    [Parameter(Mandatory = $true)][string]$Store,
    [Parameter(Mandatory = $true)][string]$Python,
    [string]$SourceCommit = "",
    [string]$TaskName = "Boston311 daily City file",
    [string[]]$Times = @("10:30", "12:30", "15:30", "19:30", "22:30")
)
$ErrorActionPreference = "Stop"

$source = Join-Path $PSScriptRoot "collect.py"
if (-not (Test-Path $source)) { throw "collect.py is not beside this script" }
if (-not (Test-Path $Python)) { throw "no Python at $Python" }
$windowless = Join-Path (Split-Path $Python -Parent) "pythonw.exe"
if (-not (Test-Path $windowless)) { $windowless = $Python }

$Store = [System.IO.Path]::GetFullPath($Store)
$folder = Join-Path $Store "collector"
New-Item -ItemType Directory -Force $folder | Out-Null
$installed = Join-Path $folder "collect.py"
Copy-Item $source $installed -Force
$hash = (Get-FileHash $installed -Algorithm SHA256).Hash.ToLower()

$arguments = '"' + $installed + '" run --store "' + $Store + '"'
$action = New-ScheduledTaskAction -Execute $windowless -Argument $arguments -WorkingDirectory $Store
$triggers = @()
foreach ($t in $Times) { $triggers += New-ScheduledTaskTrigger -Daily -At $t }
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$triggers += New-ScheduledTaskTrigger -AtLogOn -User $me
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -RunOnlyIfNetworkAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 45) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 10)
$principal = New-ScheduledTaskPrincipal -UserId $me -LogonType Interactive -RunLevel Limited
$description = "Keeps a private daily copy of the City of Boston's published 311 file for a research study. Reads data.boston.gov only."
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $triggers -Settings $settings -Principal $principal -Description $description -Force | Out-Null

$record = [ordered]@{
    installed_at_utc    = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ")
    source_commit       = $SourceCommit
    collect_py_sha256   = $hash
    task_name           = $TaskName
    times               = $Times
    runs_at_sign_in     = $true
    runs_after_a_missed_start = $true
}
$record | ConvertTo-Json | Out-File -FilePath (Join-Path $folder "install.json") -Encoding utf8

$task = Get-ScheduledTask -TaskName $TaskName
Write-Output ("registered: " + $task.TaskName + " | state: " + $task.State + " | triggers: " + $task.Triggers.Count + " | collector sha256: " + $hash.Substring(0, 12))
