# Hyperion — Interactive Exoplanet Dashboard

This repository contains a Streamlit-based dashboard and a proposed React + TypeScript frontend with a small FastAPI backend to serve the SQLite database.

Run backend (FastAPI)

1. Install Python deps:

```powershell
python -m pip install -r requirements.txt
python -m pip install fastapi uvicorn
```

2. Run the API server:

```powershell
python -m uvicorn backend.api:app --reload --port 8000
```

Run frontend (React + Vite)

1. Change to frontend folder and install npm deps:

```powershell
cd frontend
npm install
npm run dev
```

Notes

- The FastAPI backend serves `/api/candidates` and a mock prediction endpoint `/api/predict_exoplanet_probability`.
- The React frontend is a minimal scaffold that fetches `/api/candidates` and displays a table plus a modal. You can further customize styling to match your HTML mockup.
