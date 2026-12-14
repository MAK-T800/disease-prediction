# Split Deployment Guide (Option A: Vercel Frontend + Render / Railway Backend)

This repository is pre-configured for **Split Deployment**:
- **Vercel** hosts the lightweight static UI (`public/` — **~268 KB**, 14 pages) plus a 2 KB Node.js catch-all API proxy (`api/[...path].js`). `.vercelignore` excludes all Python files, models, and datasets so Vercel never hits its 250 MB serverless limit.
- **Render** or **Railway** hosts the full Python/Flask ML API (`screening/server.py`, serving all 66-disease symptom NLP/ensemble routes, 12 clinical/signal/imaging models, and server-side PDF case report exports).

---

## Step 1: Deploy the Flask ML Backend (Pick Render OR Railway)

### Option 1A — Render (1-Click Blueprint)
1. Go to [Render Dashboard](https://dashboard.render.com/) -> **New +** -> **Blueprint**.
2. Connect your GitHub repository (`MAK-T800/disease-prediction`).
3. Render automatically reads [`render.yaml`](render.yaml) and creates the **`medpredict-api`** web service:
   - Installs lightweight runtime packages from `requirements.txt` (pure-NumPy vision/MRI inference — no PyTorch or Pandas needed on Render!).
   - Starts Gunicorn: `gunicorn --chdir screening --workers 1 --threads 2 --timeout 120 --bind 0.0.0.0:$PORT server:app`.
   - Health check: `/api/health`.
4. Wait for the first deploy to turn **Live**, then copy your backend URL (e.g., `https://medpredict-api.onrender.com`).

> **Tip (Render Free Tier):** Free Render instances sleep after 15 minutes of inactivity and take ~30–50 seconds to wake on the first request. The Vercel UI displays `◌ Waking up API…` automatically until `/api/health` responds.

### Option 1B — Railway
1. Go to [Railway](https://railway.com/) -> **New Project** -> **Deploy from GitHub repo** -> select `MAK-T800/disease-prediction`.
2. Railway automatically detects [`railway.json`](railway.json) and [`Procfile`](Procfile), builds CPU-only PyTorch + `requirements.txt`, and runs Gunicorn on `$PORT`.
3. Under **Settings -> Networking**, click **Generate Domain** and copy your backend URL (e.g., `https://medpredict-api-production.up.railway.app`).

---

## Step 2: Deploy the Static UI + API Proxy on Vercel

1. Go to [Vercel](https://vercel.com/new) -> **Import Git Repository** -> select `MAK-T800/disease-prediction`.
2. Leave **Root Directory** as `./` and **Framework Preset** as **Other** (Vercel automatically reads [`vercel.json`](vercel.json) and [`.vercelignore`](.vercelignore)).
3. `api/[...path].js` is already pre-configured with your Render backend (`https://medpredict-api-jtvh.onrender.com`) as its default fallback. You can optionally override it anytime under **Environment Variables** (`BACKEND_URL`).
4. Click **Deploy**.

Once deployed:
- All pages (`/`, `/symptoms`, `/cardiac`, `/mri`, `/ecg`, etc.) serve directly from Vercel's global CDN (`public/`).
- Every `/api/*` request (including JSON predictions, PNG sample scans, and PDF report downloads) is transparently proxied through `api/[...path].js` to your Render/Railway backend with zero CORS errors.

---

## Optional Security Hardening
After your Vercel URL is live (e.g., `https://disease-prediction.vercel.app`), you can restrict direct cross-origin requests on your Render/Railway backend by setting the backend environment variable:
```text
ALLOWED_ORIGINS=https://disease-prediction.vercel.app
```

---

## Rebuilding the Static Frontend After UI Edits
Whenever you edit templates or static CSS/JS files, regenerate `public/` before pushing:
```powershell
& "C:\Users\mak\AppData\Local\Programs\Python\Python313\python.exe" scripts/build_vercel_ui.py
```
