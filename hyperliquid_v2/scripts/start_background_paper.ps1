param(
    [string]$ConfigPath = "hyperliquid_v2\paper_candidates_short.json",
    [int]$PollSeconds = 60
)

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root

$stateDir = Join-Path $root "hyperliquid_v2\paper_output\background"
$statePath = Join-Path $stateDir "runner_state.json"
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null

if (-not (Test-Path $ConfigPath)) {
    throw "Config file not found: $ConfigPath"
}

$configFull = (Resolve-Path $ConfigPath).Path

if (Test-Path $statePath) {
    $existing = Get-Content $statePath -Raw | ConvertFrom-Json
    $existingProcess = Get-Process -Id $existing.pid -ErrorAction SilentlyContinue
    if ($existingProcess) {
        Write-Host "Background paper runner is already active."
        Write-Host "PID: $($existing.pid)"
        Write-Host "Config: $($existing.config_path)"
        Write-Host "Stdout: $($existing.stdout_log)"
        Write-Host "Stderr: $($existing.stderr_log)"
        exit 0
    }
}

$stamp = Get-Date -Format "yyyyMMddTHHmmss"
$stdoutLog = Join-Path $stateDir "paper_$stamp.stdout.log"
$stderrLog = Join-Path $stateDir "paper_$stamp.stderr.log"
$args = "-m hyperliquid_v2 --paper-config `"$configFull`" --paper-loop --paper-sleep-seconds $PollSeconds"

$process = Start-Process -FilePath "python" -ArgumentList $args -WorkingDirectory $root -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -WindowStyle Hidden -PassThru

$payload = [ordered]@{
    pid = $process.Id
    config_path = $configFull
    stdout_log = $stdoutLog
    stderr_log = $stderrLog
    poll_seconds = $PollSeconds
    started_at = (Get-Date).ToString("o")
} | ConvertTo-Json

Set-Content -Path $statePath -Value $payload -Encoding utf8

Write-Host "Started background paper runner."
Write-Host "PID: $($process.Id)"
Write-Host "Config: $configFull"
Write-Host "Stdout: $stdoutLog"
Write-Host "Stderr: $stderrLog"
Write-Host "Monitor: python -m hyperliquid_v2 --paper-config $ConfigPath --paper-tail"
