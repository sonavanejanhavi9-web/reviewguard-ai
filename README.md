# ReviewGuard AI

ReviewGuard AI is a local-first product-review intelligence mini-project. It combines sentiment analysis, lightweight aspect sentiment, explainable authenticity-risk signals, duplicate similarity, review-burst detection and product-level analytics. It is designed for local use on Windows PowerShell.

## Features

- JWT registration/login with bcrypt password hashing.
- Single-review analysis with sentiment confidence, aspect signals, trust score, authenticity-risk estimate and SQLite history.
- CSV batch analysis (up to 5,000 rows / 12 MB) with sentiment, aspects, rating mismatch, possible duplicates, daily review bursts and dashboard insights.
- Feedback, review history filters, anomaly log and Recharts dashboard.
- Demo Mode works without model artifacts and is labelled as heuristic. No trained metrics or datasets are fabricated.

## Architecture

- `frontend/`: Next.js App Router, TypeScript, Tailwind CSS, Recharts, Lucide React.
- `backend/`: FastAPI, SQLAlchemy, SQLite, Pydantic, JWT and bcrypt.
- `ml/training/`: independent sentiment and authenticity training pipelines.
- `ml/datasets/`: put your separately labelled CSV training datasets here.
- `ml/models/`: trained joblib artifacts are written here.
- `sample_data/demo_reviews.csv`: synthetic example reviews for a manual demo upload; do not use this as a benchmark dataset.

## Dataset setup

Two distinct labelled datasets are required for trained models:

1. **Sentiment**: product-review text labelled `positive`, `neutral` or `negative`.
2. **Authenticity**: review text independently labelled `genuine` or `fake` (common equivalents such as `real` / `spam` are mapped by the training script).

Place CSV files in `ml/datasets/sentiment/` and `ml/datasets/authenticity/`. No dataset is bundled and no external dataset download is implied. Do not assume a sentiment dataset contains authenticity labels.

Default sentiment columns: `review_text`, `sentiment`. Default authenticity columns: `review_text`, `label`; optional authenticity columns: `rating`, `verified_purchase`. Column names can be configured through command-line arguments. Ensure labels are meaningful and the dataset has both classes; small datasets can produce unreliable estimates.

## Installation (Windows PowerShell)

Open two PowerShell terminals in the extracted `reviewguard-ai` folder.

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload
```

Backend: <http://localhost:8000>  
API docs: <http://localhost:8000/docs>  
Health check: <http://localhost:8000/health>

If PowerShell blocks activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again. The database `backend/reviewguard.db` and required tables are created automatically.

Set a private random `SECRET_KEY` in `backend/.env` before using this beyond a local classroom demo. Never commit `.env` or real credentials.

### 2. Frontend

In a second terminal:

```powershell
cd frontend
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

Frontend: <http://localhost:3000>  
`NEXT_PUBLIC_API_URL` defaults to `http://localhost:8000`.

Register an account from the landing page. Analysis records are scoped to that user. Ensure the backend is running before using the frontend.

## Training

Run from the repository root after installing backend requirements in its virtual environment.

Sentiment model:

```powershell
python ml/training/train_sentiment.py
```

Custom sentiment CSV or column names:

```powershell
python ml/training/train_sentiment.py --csv ml/datasets/sentiment/my_reviews.csv --text-column review_text --label-column sentiment
```

Authenticity model:

```powershell
python ml/training/train_authenticity.py
```

Custom authenticity CSV or column names:

```powershell
python ml/training/train_authenticity.py --csv ml/datasets/authenticity/labelled_reviews.csv --text-column review_text --label-column label --rating-column rating --verified-column verified_purchase
```

The scripts print test-set accuracy, weighted precision, recall, F1 and a classification report based on the supplied data. They save the vectorizer and classifier as `.joblib` files under `ml/models/`. Restart the backend after training so it loads the newly saved artifacts. Authenticity training uses TF-IDF plus eight lightweight linguistic/metadata features; inference uses the same feature layout. Metrics are dataset-dependent and should not be compared across unrelated splits as if they were universal.

## Demo

1. Start the backend and frontend.
2. Register a local account.
3. Use **Analyze review** for a single review, or **Dataset analysis** and select `sample_data/demo_reviews.csv`.
4. Dashboard and history populate from analyses saved in SQLite.
5. Until both trained models are available, the interface labels the results **Demo Model**. The fallback is a transparent heuristic, not trained machine learning.

## Limitations

- Demo fallback sentiment and authenticity estimates are simple heuristics, not trained ML.
- Aspect sentiment uses a configurable aspect dictionary and local context heuristics.
- Similar wording, promotional language, rating mismatch and review bursts are signals only; legitimate reviews can trigger them.
- Authenticity risk is not proof of fraud. Dataset bias, label quality and distribution shifts affect model reliability.
- This project is intended for education and local demonstrations, not high-stakes moderation or legal determinations.

## Future work

- Validate against larger, independently labelled datasets and review class-level metrics.
- Improve aspect extraction and aspect-specific sentiment with labelled examples.
- Calibrate classifier probabilities and assess precision/recall at chosen thresholds.
- Add model versioning and richer downloadable analysis reports.
