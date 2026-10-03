$ErrorActionPreference = "Stop"

Write-Host "QGIF FINAL RESEARCH RUN" -ForegroundColor Cyan
Write-Host ""

if (-not (Test-Path ".\cnn_tiles_dataset.csv")) {
    throw "cnn_tiles_dataset.csv is missing from the QGIF project root."
}

Write-Host "Recording dataset SHA256..." -ForegroundColor Yellow
Get-FileHash ".\cnn_tiles_dataset.csv" -Algorithm SHA256 |
    Format-List |
    Out-File ".\FINAL_DATASET_SHA256.txt"

Write-Host "Checking Python..." -ForegroundColor Yellow
python --version

Write-Host "Installing/confirming final training dependencies..." -ForegroundColor Yellow
python -m pip install numpy pandas scikit-learn xgboost Pillow torch matplotlib joblib

Write-Host ""
Write-Host "Starting FINAL research experiment..." -ForegroundColor Green
python ".\train_final_research.py"

Write-Host ""
Write-Host "FINAL OUTPUT FILES" -ForegroundColor Cyan
Get-ChildItem ".\final_research_results" -Recurse |
    Select-Object FullName, Length |
    Format-Table -AutoSize

Write-Host ""
Write-Host "DONE" -ForegroundColor Green
