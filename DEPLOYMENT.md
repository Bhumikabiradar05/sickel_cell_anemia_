# Deployment, Security & Clinical Governance Documentation

> **Clinical Decision-Support System:** Intended for supervised clinical risk assessment,
> genetic counselling support, and inheritance analysis by qualified healthcare professionals.
> Not certified for autonomous clinical diagnosis.

## 1. Architecture Overview

| Module | Responsibility |
|---|---|
| `src/app.py` | Authenticated 8-section clinical Streamlit application (entry point) |
| `src/api.py` | FastAPI backend (`/health`, `/analyze-vcf`, `/parental-risk`) |
| `src/inheritance_engine.py` | Couple evidence reconciliation, HPLC/CBC validation, conflict detection, dynamic 2×2 Punnett square |
| `src/vcf_parser.py` | VCF v4.x parsing, QC (`FILTER`, `DP`, `GQ`), ACMG Table 5 rules, Mendelian offspring math |
| `src/database.py` | SQLite persistence (`data/clinical_cases.db`), PBKDF2-SHA256 auth, 4-role RBAC, immutable `audit_logs`, backup |
| `src/ml_service.py` | Validated inference wrappers for `models/severity_bundle.joblib` (XGBoost + SHAP) and `models/hbb_cnn_real.pt` (12-ch HBB CNN) |
| `src/pdf_report.py` | Dynamic 19-section clinical PDF generator via `reportlab` |

## 2. Deployment Configuration Files
- **Streamlit Community Cloud:** `.streamlit/config.toml`, `requirements.txt`, `packages.txt`, `runtime.txt` (`python-3.11.11`), `.gitignore` (excludes `data/raw/` and local SQLite DBs while keeping trained models under `models/`). Main file path: `src/app.py`.
- **Docker / Render:** `Dockerfile`, `.dockerignore`, `render.yaml` (`healthCheckPath: /_stcore/health`).

## 3. Environment Variables (Production Security)
Set these securely in your hosting dashboard (Streamlit Cloud **Secrets** / Render **Environment Variables**):
- `MPLBACKEND=Agg`
- `CLINICAL_DB_PATH=/app/data/clinical_cases.db` (optional custom writable path)
- `SHOW_CLINICAL_ACCESS_GUIDE=false` (set `false` on public URLs; `true` only for supervised evaluation)
- `CLINICAL_ADMIN_PASSWORD` (override default seeded Admin password)
- `CLINICAL_DOCTOR_PASSWORD` (override default seeded Doctor password)
- `CLINICAL_COUNSELLOR_PASSWORD` (override default seeded GeneticCounsellor password)
- `CLINICAL_PATIENT_PASSWORD` (override default seeded PatientReadOnly password)

## 4. Deploy to Get a Verified Live URL

### Option A (Recommended — Preserves SQLite Across Restarts): Render Blueprint
[render.yaml](render.yaml) mounts a persistent 1 GB disk at `/var/data` (`CLINICAL_DB_PATH=/var/data/clinical_cases.db`) and runs the CPU-only PyTorch Docker container ([Dockerfile](Dockerfile)). *(Requires a Render Starter web service + 1 GB disk.)*

1. Push to GitHub from PowerShell:
```powershell
git init
git add .
git commit -m "Deploy Sickle Cell Clinical Assessment & Genetic Counselling System"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```
2. Open `https://dashboard.render.com` → **New +** → **Blueprint** → connect `<YOUR_USERNAME>/<YOUR_REPO>`.
3. Enter your environment secrets (`CLINICAL_ADMIN_PASSWORD`, `CLINICAL_DOCTOR_PASSWORD`, `CLINICAL_COUNSELLOR_PASSWORD`, `CLINICAL_PATIENT_PASSWORD`).
4. Click **Apply** → wait for `/_stcore/health` to turn green and open your `https://<service>.onrender.com` URL.

### Option B (Free Tier — Ephemeral Filesystem; SQLite Resets on Reboot): Streamlit Community Cloud
1. Open `https://share.streamlit.io` → **Create app** → select `<YOUR_USERNAME>/<YOUR_REPO>`, branch `main`, **Main file path** `src/app.py`.
2. In **Advanced settings**, choose Python `3.11`, add secrets in TOML, and click **Deploy**.

## 5. Local Startup & Test Commands (PowerShell)

```powershell
# Launch Clinical Streamlit App
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m streamlit run src/app.py

# Launch FastAPI Backend
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Run Automated Test Suites
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m pytest -p no:faulthandler -o addopts="" -v tests/test_inheritance_engine.py
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m pytest -p no:faulthandler -o addopts="" -v tests/test_clinical_system.py
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m pytest -p no:faulthandler -o addopts="" -v tests/test_vcf_parser.py tests/test_download_real_data.py
C:\Users\Bhumika\AppData\Local\Python\bin\python.exe -m pytest -p no:faulthandler -o addopts="" -v tests/test_pipeline.py
```

## 6. Unresolved Clinical Validation Requirements
1. **Model Validation:** `models/severity_bundle.joblib` and `models/hbb_cnn_real.pt` require prospective clinical validation before independent patient-care deployment.
2. **Genomic Panel Scope:** Covers `rs334` (HbS), `rs33930165` (HbC), and 3 HbF modifiers; α-thalassaemia deletions, β⁰/β⁺ thalassaemia mutations, structural variants, and phasing require dedicated clinical assays.
3. **Storage:** Hosted ephemeral containers reset SQLite `data/clinical_cases.db` on redeploy unless backed by a persistent disk volume (e.g. Render Disk) or managed PostgreSQL.
