# Launch FishLens FastAPI Backend (:8000) and Next.js Frontend (:4000)
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting FishLens FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root'; .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 8000"

Write-Host "Starting FishLens Next.js Frontend on http://localhost:4000 ..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$root\frontend'; npx next dev -p 4000"
