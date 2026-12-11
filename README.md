# Insurance Premium Category Predictor

An end-to-end Machine Learning web application that predicts insurance risk/premium categories (`Low Risk`, `Medium Risk`, `High Risk`) using a **scikit-learn** `RandomForestClassifier` pipeline served via **FastAPI** and consumed by a **Streamlit** UI.

## Files

- `fastapi_ml_model.ipynb` — Feature engineering & model training notebook
- `data.csv` — Dataset used to train the classifier
- `model.pkl` — Serialized scikit-learn preprocessing + Random Forest pipeline
- `app.py` — FastAPI inference server (`POST /predict`)
- `front.py` — Streamlit frontend UI

## Run Locally

Install dependencies:

```bash
cd insurance-premium-predictor
pip install -r requirements.txt
```

Start the FastAPI backend (Terminal 1):

```bash
cd insurance-premium-predictor
uvicorn app:app --reload --port 8000
```

Start the Streamlit frontend (Terminal 2):

```bash
cd insurance-premium-predictor
streamlit run front.py
```

- FastAPI Swagger UI: `http://127.0.0.1:8000/docs`
- Streamlit App: `http://localhost:8501`

## Push to GitHub

```bash
cd insurance-premium-predictor
git init
git add .
git commit -m "Initial commit: Insurance Premium ML Predictor"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```
