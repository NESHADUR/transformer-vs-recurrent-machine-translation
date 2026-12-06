# Train all nine experiments (3 models x 3 language pairs) on Windows.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Resume
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -ExtraArgs @('--epochs','30')
param(
    [switch]$Resume,
    [int]$Seed = 13,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
New-Item -ItemType Directory -Force -Path "runs\_logs" | Out-Null

$pairs  = @("en-de", "en-fr", "en-cs")
$models = @("transformer", "lstm_gru", "rnn_gru")

python -m mtlab.selftest
if ($LASTEXITCODE -ne 0) { throw "selftest failed - fix the pipeline before training" }

foreach ($pair in $pairs) {
    foreach ($model in $models) {
        Write-Host ("=" * 70) -ForegroundColor Cyan
        Write-Host ">>> $pair / $model / seed $Seed   ($(Get-Date -Format HH:mm:ss))" -ForegroundColor Cyan
        Write-Host ("=" * 70) -ForegroundColor Cyan

        $args = @("-m", "mtlab.train", "--pair", $pair, "--model", $model, "--seed", "$Seed")
        if ($Resume) { $args += "--resume" }
        $args += $ExtraArgs

        python @args
        if ($LASTEXITCODE -ne 0) { throw "training failed for $pair / $model" }
    }
}

Write-Host "All runs finished. Building tables and figures..." -ForegroundColor Green
python -m mtlab.aggregate --root runs --out results
