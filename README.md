# Credit Ledger — Explainable Credit-Risk Assessment

## Live application

Try the deployed application: [Open Credit Ledger](https://credit-risk-assesment-using-shap-okmk.onrender.com/)

A browser-based credit-risk assessment demo backed by a FastAPI prediction API and a pre-trained machine-learning model. The interface collects applicant and loan details, then displays the model's estimated probability of default and the configured decision threshold.

> **Important:** This is an educational decision-support demo, not a lending decision or a substitute for a regulated credit-underwriting process. Predictions can be biased or inaccurate and should not be used to make real credit decisions without appropriate validation, governance, and legal review.

## Project structure

- `main.py` — FastAPI application, model loading, readiness check, and prediction endpoint.
- `index.html` — application interface.
- `style.css` — layout, responsive styling, and visual theme.
- `script.js` — form handling and result rendering.
- `credit_risk_model.pkl` — serialized trained model.
- `best_threshold.pkl` — decision threshold used by the model.
- `credit_risk_dataset.csv` — project dataset.
- `Credit_Risk.ipynb` — exploratory analysis and model-development notebook.
- `requirements.txt` — pinned Python dependencies.
- `render.yaml` — Render service configuration.

## Run locally

Use Python 3.11.

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Start the API:

   ```bash
   uvicorn main:app --reload
   ```

4. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).
5. Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

The model and threshold files must be present in the repository root for the API to start.

## API

- `GET /health` — reports API readiness and whether the model is loaded.
- `POST /predict` — accepts the applicant and loan fields shown in the interface and returns:
  - `default_probability` — estimated probability of default.
  - `default_prediction` — 1 when the probability meets or exceeds the saved threshold, otherwise 0.
  - `threshold` — threshold loaded from `best_threshold.pkl`.
  - `Result` — `High Risk` or `Low Risk` model label.

## Deployment

The included `render.yaml` describes a Python web service for Render. The service installs dependencies from `requirements.txt` and starts FastAPI with Uvicorn on Render's assigned port.

## Model and data notes

The repository includes a notebook, dataset, and serialized model artifacts. Keep the model and threshold artifacts in sync: replacing one without the other can change prediction behavior. Review the original dataset's terms and the model's training provenance before redistributing or using the artifacts.

## Responsible use

The output is a statistical estimate, not an explanation of an individual's financial circumstances and not a recommendation to approve or reject an application. Validate performance, calibration, fairness, privacy, and applicable regulatory requirements before any real-world use.
