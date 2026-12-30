# Used by setup.exe (installer-hooks.nsh, #967). Finds everything that runs from the bundled
# Python folder; with -Stop, ends it.
#   exit 0   nothing runs from there (any more)
#   exit 10  something runs from there (only without -Stop)
#   exit 1   something is still running after -Stop, or the check itself failed
#
# Each brain is first stopped by its own version's `nell supervisor stop`, so it can finish and
# save. What is left after that is ended. Runs in Windows PowerShell 5.1. ASCII only.
param(
  [Parameter(Mandatory = $true)][string]$Runtime,
  [switch]$Stop,
  [int]$TimeoutSeconds = 180
)

# A failed look at the processes must end the script, not read as "nothing runs".
$ErrorActionPreference = 'Stop'
$root = $Runtime.TrimEnd('\') + '\'

# Always call it as @(Get-Running): a function returns a single process without its array, and in
# PowerShell 5.1 that has no Count, so one running brain would look like none.
function Get-Running {
  Get-CimInstance Win32_Process | Where-Object {
      $_.ExecutablePath -and $_.ExecutablePath.StartsWith($root, [StringComparison]::OrdinalIgnoreCase)
    }
}

function Wait-Gone([int]$Seconds) {
  $until = (Get-Date).AddSeconds($Seconds)
  while (@(Get-Running).Count -gt 0) {
    if ((Get-Date) -gt $until) { return $false }
    Start-Sleep -Milliseconds 500
  }
  return $true
}

$running = @(Get-Running)
if (-not $Stop) { if ($running.Count -gt 0) { exit 10 } else { exit 0 } }

# A brain started by the app has --persona-dir <home>\personas\<name>, one started by Task
# Scheduler has --persona <name>.
$brains = @{}
foreach ($p in $running) {
  if ($p.CommandLine -match '--persona-dir[ =]+(?:"([^"]+)"|(\S+))') {
    $dir = "$($Matches[1])$($Matches[2])"
    $brains[(Split-Path $dir -Leaf)] = Split-Path (Split-Path $dir)
  } elseif ($p.CommandLine -match '--persona[ =]+(?:"([^"]+)"|(\S+))') {
    $name = "$($Matches[1])$($Matches[2])"
    if (-not $brains.ContainsKey($name)) { $brains[$name] = $env:KINDLED_HOME }
  }
}
$python = Join-Path $Runtime 'python.exe'
$ErrorActionPreference = 'Continue'  # a brain that can't be asked is ended below
foreach ($name in $brains.Keys) {
  Write-Output "Stopping $name"
  $env:KINDLED_HOME = $brains[$name]
  $env:KINDLED_NO_OVERLAY = '1'
  $null | & $python -c 'import sys; from brain.cli import main; sys.exit(main())' supervisor stop --persona $name --timeout $TimeoutSeconds
}

$ErrorActionPreference = 'Stop'
if ($brains.Count -gt 0 -and (Wait-Gone 10)) { exit 0 }
@(Get-Running) | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
if (Wait-Gone 10) { exit 0 }
exit 1
