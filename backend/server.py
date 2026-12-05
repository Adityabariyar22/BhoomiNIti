import os
import csv
import json
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
from pymongo import DESCENDING
from datetime import datetime
from fastapi.responses import Response

from backend.db import (
    get_db_connection, hash_password, verify_password, init_db, _next_id, _now, _without_mongo_id,
)

app = FastAPI(
    title="LandPredict AI API",
    description="Backend API with database storage, RBAC Authentication, and ML Delay Prediction",
    version="2.1.0"
)

cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.environ.get(
        "CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000",
    ).split(",")
    if origin.strip()
]

# Enable CORS for frontend (Localhost, Vercel, Render, GitHub Pages)
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path.lower()
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "ml_pipeline", "models")

clf_model = None
reg_model = None
preprocessor = None
metadata = {}

def load_models():
    global clf_model, reg_model, preprocessor, metadata
    clf_path = os.path.join(MODELS_DIR, "classifier.joblib")
    reg_path = os.path.join(MODELS_DIR, "regressor.joblib")
    prep_path = os.path.join(MODELS_DIR, "preprocessor.joblib")
    meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
    
    if os.path.exists(clf_path) and os.path.exists(prep_path):
        clf_model = joblib.load(clf_path)
        reg_model = joblib.load(reg_path)
        preprocessor = joblib.load(prep_path)
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                metadata = json.load(f)
        print("ML Models loaded successfully.")
    else:
        print("Models not found yet. Run ml_pipeline/train_model.py")


def _read_dataset_projects():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "land_acquisition_dataset-5.csv")
    csv_path = os.path.abspath(csv_path)
    if not os.path.exists(csv_path):
        return []

    projects = []
    with open(csv_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if not row.get("project_id"):
                continue
            record = dict(row)
            record["affected_families"] = int(record.get("num_affected_families", record.get("affected_families", 0)) or 0)
            record["is_delayed"] = int(record.get("is_delayed", 0) or 0)
            record["delay_days"] = int(float(record.get("delay_days", 0) or 0))
            record["legal_disputes_count"] = int(record.get("legal_disputes_count", 0) or 0)
            record["public_objections_count"] = int(record.get("public_objections_count", 0) or 0)
            record["pending_approvals_count"] = int(record.get("pending_approvals_count", 0) or 0)
            record["num_departments_involved"] = int(record.get("num_departments_involved", 3) or 3)
            projects.append(record)
    return projects


@app.on_event("startup")
def startup_event():
    init_db()
    load_models()

@app.get("/api/health")
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "LandPredict AI Backend (MoRTH)",
        "models_loaded": clf_model is not None and reg_model is not None,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


# =========================================================
# AUTHENTICATION & RBAC SCHEMAS AND ENDPOINTS
# =========================================================

class LoginRequest(BaseModel):
    email: str
    password: str

class SignupRequest(BaseModel):
    first_name: str
    last_name: str
    email: str
    organization: str
    role: str = "Revenue Inspector"
    password: str

class ProfileUpdateRequest(BaseModel):
    email: str
    first_name: Optional[str] = None
    last_name: Optional[str] = None
    organization: Optional[str] = None
    role: Optional[str] = None
    new_password: Optional[str] = None

# Role permissions definition
ROLE_PERMISSIONS = {
    "Administrator": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": True,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": True,
        "can_export_reports": True,
        "role_badge_color": "#9333ea",
        "description": "Full administrative access across all modules, projects, users and system configurations."
    },
    "CALA Project Director": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#0284c7",
        "description": "Project Director access. Can initiate land acquisitions, update Bhoomi Rashi milestones, and disburse compensation."
    },
    "Revenue Inspector": {
        "can_create_project": False,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#16a34a",
        "description": "Field Revenue Inspector. Can inspect cadastral Khasra records, log land disputes, and run delay risk analytics."
    },
    "Data Analyst": {
        "can_create_project": True,
        "can_edit_project": True,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#059669",
        "description": "Analytics specialist. Can run simulations, export reports, and analyze bottlenecks."
    },
    "Public Auditor": {
        "can_create_project": False,
        "can_edit_project": False,
        "can_delete_project": False,
        "can_predict_delay": True,
        "can_access_portals": True,
        "can_manage_users": False,
        "can_export_reports": True,
        "role_badge_color": "#64748b",
        "description": "Read-Only Auditor. Can view dashboard metrics, inspect GIS maps, and download compliance reports."
    }
}

@app.post("/api/auth/login")
def login(req: LoginRequest):
    database = get_db_connection()
    if database is None:
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

    user = _without_mongo_id(database.users.find_one({"email": req.email.strip().lower()}))

    if not user:
        raise HTTPException(status_code=401, detail="Invalid email address. User not found.")

    if not verify_password(req.password.strip(), user["password_hash"]):
        raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")

    role = user["role"]
    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])

    return {
        "status": "success",
        "message": "Login successful",
        "user": {
            "id": user["id"],
            "first_name": user["first_name"],
            "last_name": user["last_name"],
            "full_name": f"{user['first_name']} {user['last_name']}",
            "email": user["email"],
            "organization": user["organization"],
            "role": role,
            "permissions": perms
        }
    }

@app.post("/api/auth/signup")
def signup(req: SignupRequest):
    database = get_db_connection()
    if database is None:
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

    email_clean = req.email.strip().lower()

    if database.users.find_one({"email": email_clean}):
        raise HTTPException(status_code=400, detail="An account with this email already exists.")

    if req.role == "Administrator":
        raise HTTPException(status_code=403, detail="Administrator role is restricted to admin@landpredict.gov.in.")

    pwd_hash = hash_password(req.password.strip())
    role = req.role if req.role in ROLE_PERMISSIONS and req.role != "Administrator" else "Revenue Inspector"
    user_id = _next_id(database, "users")
    database.users.insert_one({
        "id": user_id, "first_name": req.first_name.strip(), "last_name": req.last_name.strip(),
        "email": email_clean, "organization": req.organization.strip(), "role": role,
        "password_hash": pwd_hash, "is_active": 1, "created_at": _now(),
    })

    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])
    return {
        "status": "success",
        "message": "Account created successfully.",
        "user": {
            "id": user_id,
            "first_name": req.first_name,
            "last_name": req.last_name,
            "full_name": f"{req.first_name} {req.last_name}",
            "email": email_clean,
            "organization": req.organization,
            "role": role,
            "permissions": perms
        }
    }

@app.put("/api/auth/profile")
def update_profile(req: ProfileUpdateRequest):
    database = get_db_connection()
    if database is None:
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

    user = database.users.find_one({"email": req.email.strip().lower()})
    if not user:
        raise HTTPException(status_code=404, detail="User not found.")

    first = req.first_name if req.first_name is not None else user["first_name"]
    last = req.last_name if req.last_name is not None else user["last_name"]
    org = req.organization if req.organization is not None else user["organization"]
    role = user["role"]
    if req.role is not None and req.role in ROLE_PERMISSIONS:
        if req.role == "Administrator" and user["email"] != "admin@landpredict.gov.in":
            raise HTTPException(status_code=403, detail="Administrator role is restricted to admin@landpredict.gov.in.")
        role = req.role
    update = {"first_name": first, "last_name": last, "organization": org, "role": role}
    if req.new_password and req.new_password.strip():
        update["password_hash"] = hash_password(req.new_password.strip())
    database.users.update_one({"_id": user["_id"]}, {"$set": update})

    perms = ROLE_PERMISSIONS.get(role, ROLE_PERMISSIONS["Revenue Inspector"])
    return {
        "status": "success",
        "message": "Profile updated successfully.",
        "user": {
            "id": user["id"],
            "first_name": first,
            "last_name": last,
            "full_name": f"{first} {last}",
            "email": user["email"],
            "organization": org,
            "role": role,
            "permissions": perms
        }
    }

# =========================================================
# PROJECT CRUD WITH DATABASE STORAGE
# =========================================================

class ProjectCreateRequest(BaseModel):
    project_id: str
    project_name: Optional[str] = None
    state: str
    district: Optional[str] = "District-1"
    district_code: Optional[str] = "DIS-01"
    project_type: str = "Highway"
    land_type: str = "Private Agricultural"
    land_area_acres: float
    affected_families: int = 10
    num_departments_involved: int = 3
    notification_age_days: int = 180
    acquisition_stage: str = "Section 3D"
    compensation_status: str = "In Progress"
    compensation_disbursed_pct: float = 40.0
    possession_status: str = "Partial Possession"
    legal_disputes_count: int = 0
    court_case_pending: int = 0
    rehabilitation_required: int = 0
    rehabilitation_progress_pct: float = 0.0
    stakeholder_responsiveness_score: float = 7.0
    historical_dept_performance_score: float = 65.0
    public_objections_count: int = 0
    pending_approvals_count: int = 1
    budget_utilization_pct: float = 50.0
    monsoon_season_overlap: int = 0
    description: Optional[str] = ""

@app.get("/api/projects")
def get_projects(
    state: Optional[str] = None,
    project_type: Optional[str] = None,
    status: Optional[str] = None,
    delayed: Optional[str] = None,
    limit: int = 10000,
    offset: int = 0
):
    database = get_db_connection()

    if database is not None:
        query = {}
        conditions = []

        if state and state.lower() != "all":
            conditions.append({"state": state})

        if project_type and project_type.lower() != "all":
            conditions.append({"project_type": project_type})

        if status and status.lower() != "all":
            st = status.lower()
            if st == "active":
                conditions.append({"is_delayed": 0, "possession_status": {"$ne": "Full Possession"}})
            elif st == "delayed":
                conditions.append({"$or": [{"is_delayed": 1}, {"delay_days": {"$gt": 0}}]})
            elif st == "completed":
                conditions.append({"possession_status": "Full Possession", "is_delayed": 0})

        if delayed == "delayed":
            conditions.append({"is_delayed": 1})
        elif delayed == "not-delayed":
            conditions.append({"is_delayed": 0})

        if conditions:
            query = {"$and": conditions}

        projects = list(database.projects.find(query, {"_id": 0}).sort("id", DESCENDING).skip(offset).limit(limit))
        total_count = database.projects.count_documents({})
        delayed_count = database.projects.count_documents({"$or": [{"is_delayed": 1}, {"delay_days": {"$gt": 0}}]})
        completed_count = database.projects.count_documents({"possession_status": "Full Possession", "is_delayed": 0})
        active_count = max(0, total_count - delayed_count - completed_count)
        return {
            "total": total_count,
            "count": len(projects),
            "active_count": active_count,
            "delayed_count": delayed_count,
            "completed_count": completed_count,
            "projects": projects
        }

    projects = _read_dataset_projects()

    if state and state.lower() != "all":
        projects = [p for p in projects if p.get("state") == state]
    if project_type and project_type.lower() != "all":
        projects = [p for p in projects if p.get("project_type") == project_type]
    if delayed == "delayed":
        projects = [p for p in projects if int(p.get("is_delayed", 0) or 0) == 1]
    elif delayed == "not-delayed":
        projects = [p for p in projects if int(p.get("is_delayed", 0) or 0) == 0]
    if status and status.lower() != "all":
        st = status.lower()
        if st == "active":
            projects = [p for p in projects if int(p.get("is_delayed", 0) or 0) == 0 and str(p.get("possession_status", "")).lower() != "full possession"]
        elif st == "delayed":
            projects = [p for p in projects if int(p.get("is_delayed", 0) or 0) == 1 or int(p.get("delay_days", 0) or 0) > 0]
        elif st == "completed":
            projects = [p for p in projects if str(p.get("possession_status", "")).lower() == "full possession" and int(p.get("is_delayed", 0) or 0) == 0]

    total_count = len(projects)
    paged = projects[offset:offset + limit]
    delayed_count = sum(1 for p in projects if int(p.get("is_delayed", 0) or 0) == 1 or int(p.get("delay_days", 0) or 0) > 0)
    completed_count = sum(1 for p in projects if str(p.get("possession_status", "")).lower() == "full possession" and int(p.get("is_delayed", 0) or 0) == 0)
    active_count = max(0, total_count - delayed_count - completed_count)
    return {
        "total": total_count,
        "count": len(paged),
        "active_count": active_count,
        "delayed_count": delayed_count,
        "completed_count": completed_count,
        "projects": paged
    }

@app.get("/api/projects/{project_id}")
def get_project_by_id(project_id: str):
    database = get_db_connection()
    if database is not None:
        proj = _without_mongo_id(database.projects.find_one({"project_id": project_id}))
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project {project_id} not found in database.")
        return proj

    projects = _read_dataset_projects()
    for proj in projects:
        if str(proj.get("project_id")) == str(project_id):
            return proj
    raise HTTPException(status_code=404, detail=f"Project {project_id} not found in local dataset.")

@app.post("/api/projects")
def create_project(req: ProjectCreateRequest):
    database = get_db_connection()
    if database is None:
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

    name = req.project_name or f"{req.state} {req.project_type} Development"

    # Use trained ML models for initial project evaluation when available
    if clf_model is None or preprocessor is None:
        load_models()

    if clf_model is not None and preprocessor is not None:
        input_df = pd.DataFrame([{
            "state": req.state,
            "project_type": req.project_type,
            "land_type": req.land_type,
            "compensation_status": req.compensation_status,
            "possession_status": req.possession_status,
            "land_area_acres": req.land_area_acres,
            "num_affected_families": req.affected_families,
            "num_departments_involved": req.num_departments_involved,
            "notification_age_days": req.notification_age_days,
            "compensation_disbursed_pct": req.compensation_disbursed_pct,
            "legal_disputes_count": req.legal_disputes_count,
            "court_case_pending": req.court_case_pending,
            "rehabilitation_required": req.rehabilitation_required,
            "rehabilitation_progress_pct": req.rehabilitation_progress_pct,
            "stakeholder_responsiveness_score": req.stakeholder_responsiveness_score,
            "historical_dept_performance_score": req.historical_dept_performance_score,
            "public_objections_count": req.public_objections_count,
            "pending_approvals_count": req.pending_approvals_count,
            "budget_utilization_pct": req.budget_utilization_pct,
            "monsoon_season_overlap": req.monsoon_season_overlap,
        }])
        X_proc = preprocessor.transform(input_df)
        proba = float(clf_model.predict_proba(X_proc)[0][1]) * 100.0
        is_delayed = int(clf_model.predict(X_proc)[0])
        delay_days = int(round(max(0.0, float(reg_model.predict(X_proc)[0])))) if reg_model is not None else 0
        delay_score = round(min(100.0, 0.7 * proba + 0.3 * min(100.0, (delay_days / 365.0) * 100.0)), 1)
    else:
        is_delayed = 0
        delay_days = 0
        delay_score = 0.0

    if database.projects.find_one({"project_id": req.project_id}):
        raise HTTPException(status_code=400, detail=f"Project ID {req.project_id} already exists.")

    project = req.model_dump()
    project.update({
        "id": _next_id(database, "projects"), "project_name": name, "status": "Active",
        "delay_days": delay_days, "is_delayed": is_delayed, "risk_score": delay_score,
        "risk_level": "High" if is_delayed else "Low", "prediction_status": "Evaluated",
        "source": "User Created", "created_at": _now(), "updated_at": _now(),
    })
    database.projects.insert_one(project)

    return {"status": "success", "message": f"Project {req.project_id} created successfully in the database."}

@app.delete("/api/projects/{project_id}")
def delete_project(project_id: str, user_role: Optional[str] = Header(None)):
    if user_role and user_role != "Administrator":
        raise HTTPException(status_code=403, detail="Permission Denied: Only Administrators can delete projects.")

    database = get_db_connection()
    if database is None:
        raise HTTPException(status_code=500, detail="Database connection unavailable.")

    deleted = database.projects.delete_one({"project_id": project_id}).deleted_count
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Project not found.")
    return {"status": "success", "message": f"Project {project_id} deleted from database."}

# =========================================================
# ML PREDICTION ENDPOINTS WITH DATABASE LOGGING
# =========================================================

class PredictionRequest(BaseModel):
    project_id: Optional[str] = "PROJ-NEW"
    state: str = Field(default="Uttar Pradesh")
    project_type: str = Field(default="Highway")
    land_type: str = Field(default="Private Agricultural")
    land_area_acres: float = Field(default=50.0)
    num_affected_families: int = Field(default=25)
    num_departments_involved: int = Field(default=4)
    notification_age_days: int = Field(default=365)
    compensation_status: str = Field(default="Partially Disbursed")
    compensation_disbursed_pct: float = Field(default=40.0)
    possession_status: str = Field(default="Partial Possession")
    legal_disputes_count: int = Field(default=1)
    court_case_pending: int = Field(default=1)
    rehabilitation_required: int = Field(default=1)
    rehabilitation_progress_pct: float = Field(default=50.0)
    stakeholder_responsiveness_score: float = Field(default=6.5)
    historical_dept_performance_score: float = Field(default=60.0)
    public_objections_count: int = Field(default=2)
    pending_approvals_count: int = Field(default=4)
    budget_utilization_pct: float = Field(default=45.0)
    monsoon_season_overlap: int = Field(default=0)
    court_cases_count: Optional[int] = None
    include_inferred_metrics: bool = Field(default=True)

@app.get("/api")
@app.get("/api/info")
def get_api_info():
    return {
        "platform": "LandPredict AI API",
        "status": "online",
        "database": "Configured database",
        "models_loaded": clf_model is not None,
        "version": "2.1.0"
    }

@app.get("/api/model-info")
def get_model_info():
    if not metadata:
        load_models()
    if not metadata:
        raise HTTPException(status_code=503, detail="Models not trained or loaded yet")
    return metadata

@app.post("/api/predict")
def predict_delay(req: PredictionRequest):
    if clf_model is None or preprocessor is None:
        load_models()
    if clf_model is None or preprocessor is None:
        raise HTTPException(status_code=503, detail="ML Models are still loading or not trained.")

    data_dict = {
        "state": [req.state],
        "project_type": [req.project_type],
        "land_type": [req.land_type],
        "compensation_status": [req.compensation_status],
        "possession_status": [req.possession_status],
        "land_area_acres": [req.land_area_acres],
        "num_affected_families": [req.num_affected_families],
        "num_departments_involved": [req.num_departments_involved],
        "notification_age_days": [req.notification_age_days],
        "compensation_disbursed_pct": [req.compensation_disbursed_pct],
        "legal_disputes_count": [req.legal_disputes_count],
        "court_case_pending": [req.court_case_pending],
        "rehabilitation_required": [req.rehabilitation_required],
        "rehabilitation_progress_pct": [req.rehabilitation_progress_pct],
        "stakeholder_responsiveness_score": [req.stakeholder_responsiveness_score],
        "historical_dept_performance_score": [req.historical_dept_performance_score],
        "public_objections_count": [req.public_objections_count],
        "pending_approvals_count": [req.pending_approvals_count],
        "budget_utilization_pct": [req.budget_utilization_pct],
        "monsoon_season_overlap": [req.monsoon_season_overlap]
    }
    input_df = pd.DataFrame(data_dict)

    # Transform
    X_proc = preprocessor.transform(input_df)
    
    probs = clf_model.predict_proba(X_proc)[0]
    pred_cls = int(clf_model.predict(X_proc)[0])
    proba = float(probs[1]) * 100.0
    confidence_level = round(float(max(probs[0], probs[1])) * 100.0, 1)

    pred_days = 0.0
    if reg_model is not None:
        pred_days = float(reg_model.predict(X_proc)[0])
        pred_days = max(0.0, pred_days)

    if not pred_cls:
        pred_days = min(pred_days, 15.0) if proba < 35 else pred_days
        
    if proba >= 65.0:
        risk_level = "High Risk"
        risk_color = "#ef4444"
    elif proba >= 35.0:
        risk_level = "Medium Risk"
        risk_color = "#f59e0b"
    else:
        risk_level = "Low Risk"
        risk_color = "#10b981"

    risk_factors = []
    mitigations = []

    if req.court_case_pending == 1 or req.legal_disputes_count >= 2:
        if req.include_inferred_metrics:
            litigation_desc = f"{req.legal_disputes_count} active legal dispute(s) with pending court proceedings."
        else:
            litigation_parts = []
            if req.legal_disputes_count > 0:
                litigation_parts.append(f"{req.legal_disputes_count} active legal dispute(s)")
            if req.court_case_pending == 1:
                if req.court_cases_count is not None and req.court_cases_count > 0:
                    litigation_parts.append(f"{req.court_cases_count} pending court case(s)")
                else:
                    litigation_parts.append("pending court proceedings")
            litigation_desc = " and ".join(litigation_parts).capitalize() + " reported."

        risk_factors.append({
            "title": "Litigation & Court Disputes",
            "impact": "High",
            "description": litigation_desc
        })
        mitigations.append("Convene Special Land Acquisition Lok Adalat for out-of-court consent decree settlement.")

    if req.compensation_disbursed_pct < 50.0:
        if req.include_inferred_metrics:
            comp_desc = f"Only {req.compensation_disbursed_pct}% of the compensation has been disbursed to titleholders."
        elif req.compensation_status == "Not Started":
            comp_desc = "Compensation disbursement has not started yet for affected titleholders."
        else:
            comp_desc = "Compensation is only partially disbursed to affected titleholders."

        risk_factors.append({
            "title": "Low Compensation Disbursement",
            "impact": "High",
            "description": comp_desc
        })
        mitigations.append("Expedite CALA award approvals and activate direct PFMS bank transfer to bypass district treasury delays.")

    if req.pending_approvals_count >= 4 or (req.include_inferred_metrics and req.num_departments_involved >= 5):
        if req.include_inferred_metrics:
            approval_title = "Multi-Department Approval Bottleneck"
            approval_desc = f"{req.pending_approvals_count} approvals pending across {req.num_departments_involved} line departments."
        else:
            approval_title = "Pending Approval Bottleneck"
            approval_desc = f"{req.pending_approvals_count} statutory/departmental approval(s) currently pending."

        risk_factors.append({
            "title": approval_title,
            "impact": "Medium",
            "description": approval_desc
        })
        mitigations.append("Trigger PM Gati Shakti Single-Window inter-departmental escalation meeting with district collector.")

    if req.rehabilitation_required == 1 and req.rehabilitation_progress_pct < 40.0:
        if req.include_inferred_metrics:
            rr_desc = f"R&R progress is at {req.rehabilitation_progress_pct}% for {req.num_affected_families} affected families."
        else:
            rr_desc = f"Resettlement & Rehabilitation (R&R) required for {req.num_affected_families} affected families while compensation is incomplete."

        risk_factors.append({
            "title": "Rehabilitation (R&R) Deficit",
            "impact": "Medium",
            "description": rr_desc
        })
        mitigations.append("Deploy a dedicated Resettlement & Rehabilitation (R&R) officer to complete alternate site allotment.")

    if req.public_objections_count >= 3:
        risk_factors.append({
            "title": "Elevated Public Objections",
            "impact": "Medium",
            "description": f"{req.public_objections_count} formal objections registered by local community / titleholders."
        })
        mitigations.append("Organize public hearings under Section 15 of RFCTLARR Act with gram panchayat representatives.")

    if not risk_factors:
        risk_factors.append({
            "title": "Stable Indicators",
            "impact": "Low",
            "description": "All parameters remain within normal statutory compliance tolerance limits."
        })
        mitigations.append("Maintain routine bi-weekly SLA tracking on the central portal.")

    try:
        database = get_db_connection()
        if database is not None:
            database.predictions.insert_one({
                "id": _next_id(database, "predictions"), "project_id": req.project_id,
                "delay_probability": proba, "predicted_delayed": pred_cls, "risk_level": risk_level,
                "estimated_delay": f"{int(round(pred_days))} Days", "created_at": _now(),
            })
    except Exception as db_err:
        print(f"Prediction DB log warning: {db_err}")

    risk_score = round(min(100.0, 0.7 * proba + 0.3 * min(100.0, (pred_days / 365.0) * 100.0)), 1)

    return {
        "project_id": req.project_id,
        "is_delayed": pred_cls,
        "delay_probability": round(proba, 1),
        "risk_score": risk_score,
        "confidence_level": confidence_level,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "predicted_delay_days": int(round(pred_days)),
        "risk_factors": risk_factors,
        "recommendations": mitigations
    }

# =========================================================
# STATIC FRONTEND MOUNTING FOR DIRECT BROWSER ACCESS
# =========================================================
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT_INDEX = os.path.join(ROOT_DIR, "index.html")
FRONTEND_DIR = os.path.join(ROOT_DIR, "frontend")

if os.path.exists(FRONTEND_DIR):
    @app.get("/")
    def serve_root():
        if os.path.exists(ROOT_INDEX):
            return FileResponse(ROOT_INDEX)
        return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))

    @app.get("/index.html")
    def serve_root_index():
        if os.path.exists(ROOT_INDEX):
            return FileResponse(ROOT_INDEX)
        return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))

    @app.get("/Analytics.html")
    def serve_analytics():
        return FileResponse(os.path.join(FRONTEND_DIR, "Analytics.html"))

    @app.get("/analytics.html")
    def serve_analytics_lower():
        return FileResponse(os.path.join(FRONTEND_DIR, "Analytics.html"))

    @app.get("/dashboard.html")
    def serve_dashboard():
        return FileResponse(os.path.join(FRONTEND_DIR, "dashboard.html"))

    @app.get("/projects.html")
    def serve_projects():
        return FileResponse(os.path.join(FRONTEND_DIR, "projects.html"))

    @app.get("/gisMap.html")
    def serve_gismap():
        return FileResponse(os.path.join(FRONTEND_DIR, "gisMap.html"))

    @app.get("/aiPrediction.html")
    def serve_aiprediction():
        return FileResponse(os.path.join(FRONTEND_DIR, "aiPrediction.html"))

    @app.get("/reports.html")
    def serve_reports():
        return FileResponse(os.path.join(FRONTEND_DIR, "reports.html"))

    @app.get("/createProject.html")
    def serve_createproject():
        return FileResponse(os.path.join(FRONTEND_DIR, "createProject.html"))

    @app.get("/login.html")
    def serve_login():
        return FileResponse(os.path.join(FRONTEND_DIR, "login.html"))

    @app.get("/settings.html")
    def serve_settings():
        return FileResponse(os.path.join(FRONTEND_DIR, "settings.html"))

    # Mount /frontend prefix
    app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

    # Mount root static files for assets
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="static_root")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8000")),
    )

