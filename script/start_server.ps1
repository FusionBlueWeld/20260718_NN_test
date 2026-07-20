param(
    [ValidateRange(1, 10080)]
    [int]$IdleMinutes = 120
)

$ErrorActionPreference = 'Stop'
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = [IO.Path]::GetFullPath((Join-Path $scriptDir '..'))
$runDir = Join-Path $repoRoot '.run'
$pidFile = Join-Path $runDir 'server.pid.json'
$stdoutLog = Join-Path $runDir 'server.out.log'
$stderrLog = Join-Path $runDir 'server.err.log'
$healthUri = 'http://127.0.0.1:8799/api/health'
$appUri = 'http://127.0.0.1:8799/app/index.html'

function Get-AppHealth {
    try {
        $result = Invoke-RestMethod -Uri $healthUri -Method Get -TimeoutSec 2
        if ($result.status -eq 'ok') { return $result }
    } catch {
        return $null
    }
    return $null
}

$health = Get-AppHealth
if ($null -ne $health) {
    Write-Host "Weld Response Space is already running (PID $($health.pid))."
    Write-Host "Opening $appUri"
    Start-Process $appUri
    exit 0
}

New-Item -ItemType Directory -Path $runDir -Force | Out-Null
if (Test-Path -LiteralPath $pidFile) {
    Remove-Item -LiteralPath $pidFile -Force
}

$pythonCandidates = [System.Collections.Generic.List[string]]::new()
if ($env:WELD_APP_PYTHON) { $pythonCandidates.Add($env:WELD_APP_PYTHON) }
$pythonCandidates.Add((Join-Path $repoRoot '.venv\Scripts\python.exe'))
$pythonCandidates.Add('C:\Users\tsuts\Documents\Codex\codex_env\Scripts\python.exe')
$pythonCommand = Get-Command python.exe -ErrorAction SilentlyContinue
if ($null -ne $pythonCommand) { $pythonCandidates.Add($pythonCommand.Source) }

$pythonPath = $null
foreach ($candidate in ($pythonCandidates | Select-Object -Unique)) {
    if (-not (Test-Path -LiteralPath $candidate)) { continue }
    & $candidate -c "import numpy, torch, plotly" 2>$null
    if ($LASTEXITCODE -eq 0) {
        $pythonPath = [IO.Path]::GetFullPath($candidate)
        break
    }
}
if ($null -eq $pythonPath) {
    throw 'Python environment with numpy, torch, and plotly was not found. Set WELD_APP_PYTHON to the correct python.exe.'
}

$idleSeconds = $IdleMinutes * 60
$arguments = @(
    'serve_app.py',
    '--host', '127.0.0.1',
    '--port', '8799',
    '--idle-timeout', [string]$idleSeconds,
    '--pid-file', '.run/server.pid.json'
)

Write-Host "Starting Weld Response Space (automatic stop after $IdleMinutes idle minutes)..."
$serverProcess = Start-Process `
    -FilePath $pythonPath `
    -ArgumentList $arguments `
    -WorkingDirectory $repoRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

$deadline = [DateTime]::UtcNow.AddSeconds(45)
do {
    Start-Sleep -Milliseconds 500
    $health = Get-AppHealth
    if ($null -ne $health) { break }
    $serverProcess.Refresh()
    if ($serverProcess.HasExited) { break }
} while ([DateTime]::UtcNow -lt $deadline)

if ($null -eq $health) {
    $details = if (Test-Path -LiteralPath $stderrLog) { (Get-Content -LiteralPath $stderrLog -Tail 20) -join [Environment]::NewLine } else { '' }
    throw "Server did not start successfully. $details"
}

Write-Host "Server started once (PID $($health.pid))."
Write-Host "Opening $appUri"
Start-Process $appUri
