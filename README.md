# ZipGrade-Equivalent OMR Assessment Platform (`zipgrade-app`)

A self-hosted, offline-capable Optical Mark Recognition (OMR) grading platform built for **Coolify**:
- **Zero App Store Fees:** Mobile-first Progressive Web App (PWA) with `getUserMedia` camera scanning, auto-shutter ArUco/corner tracking, `IndexedDB` offline queue, and instant SVG overlay.
- **Zero Per-Scan SaaS Fees:** Self-hosted Python FastAPI + `opencv-python-headless` 8-stage OMR engine (`< 100 ms/sheet`), `ReportLab` deterministic PDF generator, and `NumPy` psychometric analyzer (Facility, 27% Discrimination, Point-Biserial, KR-20, Cronbach's $\alpha$).
- **Hybrid Free Vision OCR:** Optional Stage 9 router forwarding only cropped handwritten score boxes / fallback student name headers to **Gemini 2.5 Flash Free Tier** $\rightarrow$ **Groq Vision Free Tier** $\rightarrow$ local fallback.

---

## Directory Structure

```text
zipgrade-app/
├── docker-compose.yml          # Coolify production compose (web + api + db)
├── .env.example                # Environment variables template
├── apps/
│   ├── api/
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   ├── app/
│   │   │   ├── main.py         # FastAPI endpoints, static PWA mount & exports
│   │   │   ├── schemas.py      # SheetLayoutDefinition & domain Pydantic models
│   │   │   ├── pdf_engine.py   # ReportLab PDFs, ArUco tags, Roster packs, Simulator
│   │   │   ├── omr_engine.py   # 8-stage OpenCV OMR pipeline (3-corner + block warp)
│   │   │   ├── ocr_router.py   # Stage 9 Gemini/Groq free OCR router
│   │   │   ├── grading.py      # Scoring engine & psychometric item analysis
│   │   │   └── storage.py      # SQLite/DB persistence & seed demo data
│   │   └── tests/
│   │       └── test_omr_e2e.py # Synthetic PDF-to-OMR distortion & analytics tests
│   └── web/
│       ├── Dockerfile
│       ├── nginx.conf          # Same-origin proxy (/api -> api:8000) & PWA headers
│       ├── index.html          # Mobile-First PWA Scanner, Review, Wizard & Analytics
│       ├── app.js              # Camera auto-shutter, IndexedDB outbox & UI controller
│       ├── styles.css
│       ├── manifest.json
│       └── sw.js               # Offline Service Worker
```

---

## Local Quickstart (Without Docker)

```powershell
cd C:\Users\lenovo\.t3\projects\divers\zipgrade-app\apps\api
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Then open **http://localhost:8000** in your browser. Everything (the PWA portal, scanner simulator, Custom Sheet Wizard, PDF generator, and Item Analysis dashboard) runs immediately on port `8000` with pre-seeded demo rosters and quizzes.

Run the automated end-to-end test suite:

```powershell
cd C:\Users\lenovo\.t3\projects\divers\zipgrade-app\apps\api
pytest -v
```

---

## Coolify Deployment Steps

1. Push `zipgrade-app/` to a Git repository (GitHub/GitLab/Gitea).
2. In Coolify, create a **New Resource $\rightarrow$ Docker Compose** pointing to `docker-compose.yml`.
3. Attach your domain with **HTTPS enabled** (mandatory for iOS Safari & Android Chrome `getUserMedia` camera access).
4. Set environment variables from `.env.example` (generate `BETTER_AUTH_SECRET` via `openssl rand -hex 32`; optionally add `GEMINI_API_KEY` / `GROQ_API_KEY` / `R2_*`).
5. Deploy! Route your public HTTPS domain to the `web` service (container port `3000`; host port overridable via `WEB_PORT` in `.env`), which proxies `/api/*` directly to `api:8000` on the internal Docker network. The `api` and `db` services have **no host port bindings**, so they can never collide with other containers on the Coolify host.
