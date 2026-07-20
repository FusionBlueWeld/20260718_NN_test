$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [IO.Path]::GetFullPath((Join-Path $scriptDir '..'))
$pidFile = Join-Path $repoRoot '.run\server.pid.json'
$healthUri = 'http://127.0.0.1:8799/api/health'

$health = $null
try {
    $health = Invoke-RestMethod -Uri $healthUri -Method Get -TimeoutSec 2
} catch {
    $health = $null
}

$record = $null
if (Test-Path -LiteralPath $pidFile) {
    $record = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
    if ([IO.Path]::GetFullPath([string]$record.repoRoot) -ne $repoRoot) {
        throw 'PID file does not belong to this repository. No process was stopped.'
    }
}

if ($null -ne $health -and $health.status -eq 'ok') {
    $serverPid = [int]$health.pid
    $parentPid = [int]$health.parentPid
} elseif ($null -ne $record) {
    $serverPid = [int]$record.pid
    $parentPid = [int]$record.parentPid
} else {
    Write-Host 'Weld Response Space is not running.'
    exit 0
}

$process = Get-Process -Id $serverPid -ErrorAction SilentlyContinue
if ($null -eq $process) {
    if (Test-Path -LiteralPath $pidFile) { Remove-Item -LiteralPath $pidFile -Force }
    Write-Host 'Weld Response Space is already stopped.'
    exit 0
}

if ($process.ProcessName -notlike 'python*') {
    throw "PID $serverPid is not a Python process. No process was stopped."
}

if ($null -ne $record) {
    $recordedStart = [DateTime]::Parse([string]$record.startedAt).ToUniversalTime()
    $actualStart = $process.StartTime.ToUniversalTime()
    if ([Math]::Abs(($actualStart - $recordedStart).TotalSeconds) -gt 10) {
        throw 'PID was reused by another process. No process was stopped.'
    }
}

Write-Host "Stopping Weld Response Space (PID $serverPid)..."
Stop-Process -Id $serverPid -Force
for ($i = 0; $i -lt 20; $i++) {
    if ($null -eq (Get-Process -Id $serverPid -ErrorAction SilentlyContinue)) { break }
    Start-Sleep -Milliseconds 250
}

$parent = Get-Process -Id $parentPid -ErrorAction SilentlyContinue
if ($null -ne $parent -and $parent.ProcessName -like 'python*') {
    if ($null -eq $record -or [Math]::Abs(($parent.StartTime.ToUniversalTime() - [DateTime]::Parse([string]$record.startedAt).ToUniversalTime()).TotalSeconds) -le 10) {
        Stop-Process -Id $parentPid -Force -ErrorAction SilentlyContinue
    }
}

if (Test-Path -LiteralPath $pidFile) { Remove-Item -LiteralPath $pidFile -Force }
Write-Host 'Weld Response Space stopped.'
