# Deployment Guide (HTTPS + Persistent SQLite)

No Docker orchestration is needed. Deploy as a single FastAPI service plus a static Vite build (or serve `frontend/dist` behind HTTPS).

## Backend (e.g. Render Web Service / Railway / Fly.io single volume)

1. Attach a persistent disk/volume mounted at `/var/data`.
2. Set environment variables (never commit `.env`):
   - `DATABASE_URL=sqlite:////var/data/quizloop.db`
   - `GEMINI_API_KEY=<secret>`
   - `GENERATION_MODEL=<exact model ID>`
   - `SOLVER_MODEL=<exact model ID>`
   - `EMBEDDING_MODEL=<exact model ID>`
   - `ADMIN_TOKEN=<long random secret>`
   - `CONTACT_EMAIL=<your email>`
   - `CORS_ORIGINS=https://<your-frontend-domain>`
3. Start command (from `backend/`):
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port $PORT
   ```
4. Schedule a daily backup cron running:
   ```bash
   python scripts/backup_sqlite.py --db /var/data/quizloop.db --out-dir /var/data/backups
   ```

## Frontend (Static Site — Vercel / Netlify / Render Static)

1. Root directory: `frontend/`
2. Build command: `npm run build`
3. Output directory: `dist`
4. Configure `/api/*` rewrite/proxy to your backend HTTPS URL.

## Security Checklist

- `ADMIN_TOKEN` is required (`X-Admin-Token` or `Authorization: Bearer`) on all `/api/admin/*` endpoints.
- Public `/api/feed/*` endpoints are protected by per-IP sliding-window rate limiting (`app/rate_limit.py`).
- `.env` and `data/` are excluded in `.gitignore`.
- No personal data is collected; sessions use random UUIDs.
