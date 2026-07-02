# run.ps1
Write-Host "Starting Fake News Detector..." -ForegroundColor Cyan

# Setup Backend
Write-Host "Setting up Python Backend..." -ForegroundColor Yellow
cd backend

if (!(Test-Path "venv")) {
    Write-Host "Creating Virtual Environment..."
    python -m venv venv
}

Write-Host "Installing Requirements..."
.\venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Starting FastAPI Backend Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", ".\venv\Scripts\python.exe -m uvicorn main:app --reload --host 0.0.0.0 --port 8000"

# Setup Frontend
Write-Host "Setting up Frontend..." -ForegroundColor Yellow
cd ..\frontend
Write-Host "Starting Vite Dev Server..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "npm run dev"

Write-Host "Both servers are starting in separate windows!" -ForegroundColor Cyan
Write-Host "Backend API will be at http://localhost:8000"
Write-Host "Frontend App will be at http://localhost:5173"
