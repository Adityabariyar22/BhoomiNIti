# LandPredict AI

LandPredict AI is a land acquisition and infrastructure delay prediction platform built with a **FastAPI** backend, **MongoDB** (Atlas or local) data layer, **scikit-learn** machine learning models, and a static **HTML/CSS/JavaScript** frontend.

## Project Overview

- **Backend**: FastAPI REST API for RBAC authentication, project CRUD, and ML delay prediction ([backend/server.py](backend/server.py), [backend/db.py](backend/db.py))
- **Frontend**: Multi-page dashboard, analytics charts, Leaflet GIS map, project directory, project creation, and AI delay prediction UI ([frontend/](frontend/))
- **Machine Learning**: Calibrated classification (`is_delayed`) and regression (`delay_days`) pipeline trained on 6,000 project records ([ml_pipeline/train_model.py](ml_pipeline/train_model.py))
- **Database Seeding**: Automatically initializes MongoDB indexes, seeds 4 default RBAC user accounts, and imports all **6,000** records from [frontend/land_acquisition_dataset-5.csv](frontend/land_acquisition_dataset-5.csv)

## Tech Stack

- Python 3.10+ (tested with Python 3.13)
- FastAPI & Uvicorn
- MongoDB (Atlas `mongodb+srv://` or local) with PyMongo (`pymongo[srv]`)
- Pandas / NumPy
- scikit-learn (`1.7.2`) & Joblib
- HTML / CSS / JavaScript (Chart.js, Leaflet, PapaParse)

## Repository Structure

```text
.
├── backend/
│   ├── db.py
│   └── server.py
├── frontend/
│   ├── Analytics.css / Analytics.html / Analytics.js
│   ├── aiPrediction.css / aiPrediction.html / aiPrediction.js
│   ├── createProject.css / createProject.html / createProject.js
│   ├── dashboard.css / dashboard.html / dashboard.js
│   ├── details.css / details.html / details.js
│   ├── gisMap.css / gisMap.html / gisMap.js
│   ├── land_acquisition_dataset-5.csv
│   ├── login.css / login.html / login.js
│   ├── projects.css / projects.html / projects.js
│   ├── settings.css / settings.html / settings.js
│   ├── sharedAuth.css / sharedAuth.js
│   ├── signup.html / signup.js
│   └── style.css
├── ml_pipeline/
│   ├── models/
│   │   ├── classifier.joblib
│   │   ├── regressor.joblib
│   │   ├── preprocessor.joblib
│   │   └── model_metadata.json
│   └── train_model.py
├── .env.example
├── .gitignore
├── index.html
├── README.md
├── render.yaml
├── requirements.txt
└── test_platform.py
```

## Key Features

- **Strict RBAC Authentication**: Database-verified login (`/api/auth/login`) and signup (`/api/auth/signup`), with `admin@landpredict.gov.in` as the sole `Administrator` account.
- **Executive Dashboard & Analytics**: KPIs and Chart.js visualizations across all 6,000 projects ([dashboard.html](frontend/dashboard.html), [Analytics.html](frontend/Analytics.html)).
- **Projects Directory**: Search, filter, inspect, create, and manage all 6,000 project records in one place ([projects.html](frontend/projects.html), [createProject.html](frontend/createProject.html)).
- **Interactive GIS Map**: Leaflet map plotting all 6,000 projects with filter-invariant coordinates and consistent High / Medium / Low risk tier filtering ([gisMap.html](frontend/gisMap.html)).
- **AI Delay Prediction**: Calibrated ML inference (`POST /api/predict`) returning separate `delay_probability`, `risk_score`, `confidence_level`, `predicted_delay_days`, and rule-based mitigation recommendations ([aiPrediction.html](frontend/aiPrediction.html)).

## Machine Learning Module

Implemented in [ml_pipeline/train_model.py](ml_pipeline/train_model.py) using an 80/20 stratified train/test split (`ColumnTransformer` fit strictly on `X_train`):

- **Classification (`is_delayed`)**: `CalibratedClassifierCV(RandomForestClassifier)` with sigmoid calibration (`Accuracy: 72.92%`, `ROC-AUC: 0.7483`, `Brier Score: 0.1773`)
- **Regression (`delay_days`)**: `HistGradientBoostingRegressor` (`MAE: 49.83 days`, `RMSE: 75.40 days`, `R²: 0.1333`)

Artifacts are saved in [ml_pipeline/models/](ml_pipeline/models/).

## Backend API

Entry point: [backend/server.py](backend/server.py)

- `GET /api/health`
- `POST /api/auth/login`
- `POST /api/auth/signup`
- `PUT /api/auth/profile`
- `GET /api/projects`, `GET /api/projects/{project_id}`, `POST /api/projects`, `DELETE /api/projects/{project_id}`
- `POST /api/predict`
- `GET /api/model-info`

## Local Setup

### 1. Clone the repository
```bash
git clone <repository-url>
cd LandPredict-Project
```

### 2. Create and activate a virtual environment
On Windows PowerShell (Python 3.13 recommended for `scikit-learn==1.7.2`):
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure environment variables
Copy `.env.example` to `.env` and set your MongoDB connection string (MongoDB Atlas or local MongoDB):
```env
MONGODB_URI=mongodb+srv://<username>:<db_password>@<cluster-host>/landpredict?retryWrites=true&w=majority
MONGODB_DB=landpredict
CORS_ORIGINS=http://127.0.0.1:8000,http://localhost:8000
```

### 4. Initialize the database and start the server
```powershell
python backend/db.py
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000/login.html` in your browser.

### 5. Run the verification suite
In a second terminal (with `.venv` activated while the server is running):
```powershell
python test_platform.py
```

## Default Accounts

| Role | Email | Password |
| --- | --- | --- |
| Administrator | `admin@landpredict.gov.in` | `Admin@123` |
| CALA Project Director | `cala.morth@gov.in` | `Cala@123` |
| Revenue Inspector | `revenue.officer@gov.in` | `Revenue@123` |
| Public Auditor | `auditor@sih.gov.in` | `Auditor@123` |
