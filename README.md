# DigitVision AI

AI-powered handwritten digit and numerical sequence
recognition platform.

## Technology Stack

- Python 3.11
- FastAPI
- Next.js 15
- React 19
- TypeScript
- Tailwind CSS 4

## Current Features

- REST API health endpoint
- Frontend and backend communication
- Live connection status
- Interactive API documentation

## Backend

Run from the backend directory.

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m uvicorn app.main:app --reload

## Frontend

Run from the frontend directory.

    npm ci
    npm run dev

## Local URLs

- Frontend http://127.0.0.1:3000
- Backend http://127.0.0.1:8000
- API documentation http://127.0.0.1:8000/docs

## Development Status

Phase 1 — Application foundation.

CNN integration, database persistence, prediction history
and analytics are planned for subsequent phases.

## License

MIT