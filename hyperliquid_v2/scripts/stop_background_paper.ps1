$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$statePath = Join-Path $root "hyperliquid_v2\paper_output\background\runner_state.json"

if (-not (Test-Path $statePath)) {
    Write-Host "No background paper runner state found."
    exit 0
}

$state = Get-Content $statePath -Raw | ConvertFrom-Json
$process = Get-Process -Id $state.pid -ErrorAction SilentlyContinue

if ($process) {
    Stop-Process -Id $state.pid -Force
    Write-Host "Stopped background paper runner PID $($state.pid)."
} else {
    Write-Host "Background paper runner was not active."
}

Write-Host "Last config: $($state.config_path)"
Write-Host "Stdout log: $($state.stdout_log)"
Write-Host "Stderr log: $($state.stderr_log)"
