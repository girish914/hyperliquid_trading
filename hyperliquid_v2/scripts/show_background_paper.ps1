param(
    [int]$TailLines = 20
)

$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$statePath = Join-Path $root "hyperliquid_v2\paper_output\background\runner_state.json"

if (-not (Test-Path $statePath)) {
    Write-Host "No background paper runner state found."
    exit 0
}

$state = Get-Content $statePath -Raw | ConvertFrom-Json
$process = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
$status = if ($process) { "running" } else { "stopped" }

Write-Host "Background runner status: $status"
Write-Host "PID: $($state.pid)"
Write-Host "Config: $($state.config_path)"
Write-Host "Started: $($state.started_at)"
Write-Host "Stdout: $($state.stdout_log)"
Write-Host "Stderr: $($state.stderr_log)"
Write-Host ""

if (Test-Path $state.stdout_log) {
    Write-Host "Recent stdout"
    Get-Content $state.stdout_log -Tail $TailLines
}

if (Test-Path $state.stderr_log) {
    Write-Host ""
    Write-Host "Recent stderr"
    Get-Content $state.stderr_log -Tail $TailLines
}
