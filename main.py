from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_risk_model.pkl"
THRESHOLD_PATH = BASE_DIR / "best_threshold.pkl"

model_state: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained model once when the API starts."""
    model_state["model"] = joblib.load(MODEL_PATH)
    model_state["threshold"] = float(joblib.load(THRESHOLD_PATH))
    yield
    model_state.clear()


app = FastAPI(
    title="Credit Ledger API",
    description="Credit-risk estimates with a model decision threshold.",
    version="1.0.0",
    lifespan=lifespan,
)


class LoanApplication(BaseModel):
    """Input fields expected by the trained credit-risk model."""

    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: str
    person_emp_length: float = Field(ge=0, le=60)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(ge=0, le=100)
    loan_percent_income: float = Field(ge=0, le=1)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int = Field(ge=0, le=100)


@app.get("/health")
def health():
    """Readiness check for the running API and loaded model."""
    return {"status": "ok", "model_loaded": "model" in model_state}


@app.post("/predict")
def predict(data: LoanApplication):
    model = model_state.get("model")
    threshold = model_state.get("threshold")
    if model is None or threshold is None:
        raise HTTPException(status_code=503, detail="The prediction model is not ready.")

    input_df = pd.DataFrame([data.model_dump()])
    probability = float(model.predict_proba(input_df)[0, 1])
    prediction = int(probability >= float(threshold))

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": float(threshold),
        "Result": "High Risk" if prediction else "Low Risk",
    }


# Keep API routes above this mount so they are not shadowed by the website.
# The HTML, CSS, and JavaScript files currently live beside this file.
app.mount("/", StaticFiles(directory=str(BASE_DIR / "static"), html=True), name="static")
