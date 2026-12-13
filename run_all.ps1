# Runs the whole benchmark, one model at a time.
# Usage (from this folder, with the virtual environment active):
#   .\run_all.ps1            pull and run each model, keep the models (~6.5 GB)
#   .\run_all.ps1 -Remove    delete each model after its results are saved
param([switch]$Remove)

# Run order only (smallest downloads first, so results arrive early).
# The reference used in the analysis is set by the order in config.py.
$models = @(
    "qwen2.5:3b-instruct-q4_K_M",
    "qwen2.5:3b-instruct-q2_K",
    "qwen2.5:3b-instruct-q8_0"
)

if (-not (Test-Path "data\questions.csv")) { python src\get_data.py }

foreach ($m in $models) {
    Write-Host "=== $m ==="
    $ok = $false
    foreach ($try in 1..3) {   # downloads sometimes stall; ollama resumes partial files
        ollama pull $m
        # Check the exit code, not $?: Windows PowerShell sets $? to false whenever
        # a program writes progress to stderr while output is redirected.
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        Write-Host "Pull attempt $try failed for $m, retrying..."
    }
    if (-not $ok) { Write-Host "Pull failed for $m, skipping"; continue }

    python src\run_benchmark.py --model $m
    if ($LASTEXITCODE -ne 0) {
        # Stop here and keep the model, so a fix does not mean downloading it again.
        Write-Host "Benchmark failed for $m. Model kept. Fix the error, then rerun."
        exit 1
    }
    if ($Remove) { ollama rm $m }
}

python src\analyze.py
