# v5 – Smartwatch Sentiment (Backend + Frontend)
- just open 2 terminals and from pixi.toml file run backend and frontend mentioned commands no need to go into backend and frontend subfolders ( use this if not using pixi)
## Structure

- `v5/backend`: Python FastAPI backend and modular ML code
  - `app/` – FastAPI app and routers (v4-compatible endpoints)
  - `src/` – Modular data processing, transformer, classical ML, evaluation
  - `scripts/` – Training (`run_train`) and evaluation (`run_evaluate`) scripts
  - `main.py` – FastAPI server entrypoint
- `v5/frontend`: React + Tailwind frontend (based on v4 UI, adapted to v3 features)
- `v5/main.py`: Minimal pipeline orchestrator calling scripts (train/evaluate)

## Commands

- Run pipeline orchestrator:
  - `python v5/backend/main.py` (runs train + evaluate)
  - `python v5/backend/main.py --train` (train only)
  - `python v5/backend/main.py --evaluate` (evaluate only)

- Run backend API:
  - `python -m uvicorn app.main:app --reload --port 8000`

- Frontend
  - In `v5/frontend`: run `npm install` then `npm run dev`
  - If `vite` is not found, install Node.js and rerun `npm install`

## API (v4-compatible, minimal changes required)

- `GET /models` → `{ classical_algorithms: [...] }`
- `GET /comparison` → returns `models/sentiment/results/comparison.json` if present
- `GET /wordclouds` → `{ wordclouds: ["/static/results/wordcloud_negative.png", ...] }`
- `POST /predict` → body `{ text, model_type: 'transformer'|'classical', algorithm? }`

## Notes

- Backend generates plots in `models/sentiment/results/`, served at `/static/results/...`.
- Frontend displays all available plots dynamically.
- ML code is modular; `v5/main.py` delegates to `scripts/run_train` and `scripts/run_evaluate`.
