<#
Remove the scheduled task that keeps the daily copy. The copies already kept are left where they are.

    powershell -NoProfile -ExecutionPolicy Bypass -File remove_task.ps1
#>
param([string]$TaskName = "Boston311 daily City file")
$ErrorActionPreference = "Stop"
$found = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
if ($null -eq $found) { Write-Output "no task named '$TaskName' is registered"; exit 0 }
Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Output "removed: $TaskName"
