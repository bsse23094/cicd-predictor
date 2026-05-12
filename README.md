# CI/CD Build Failure Predictor

A complete machine learning pipeline that predicts whether a CI/CD build will fail from commit metadata, serves predictions through FastAPI, and explains model decisions with SHAP.

## What Is Included

- Synthetic Travis CI-style dataset generation with 10,000 rows.
- Feature engineering for commit, branch, timing, diff size, language, and author history signals.
- Model comparison across Logistic Regression, Random Forest, and Optuna-tuned XGBoost.
- Saved production model artifacts in `models/`.
- SHAP summary and waterfall plots in `reports/`.
- FastAPI REST API with a dark themed web UI in `static/index.html`.

## Project Structure

```text
cicd-predictor/
  api/
    main.py
    schema.py
  data/
    builds.csv
    features.csv
    target.csv
  models/
    best_model.pkl
    scaler.pkl
    feature_names.pkl
    model_meta.json
    model_comparison.csv
  notebooks/
    EDA.ipynb
  reports/
    shap_summary.png
    shap_waterfall.png
  src/
    generate_data.py
    preprocess.py
    train.py
    evaluate.py
  static/
    index.html
  requirements.txt
  README.md
```

## Setup

Tested with Python 3.12.

```bash
pip install -r requirements.txt
```

## Generate Data

```bash
python src/generate_data.py
```

This creates `data/builds.csv`.

Latest generated dataset:

- Rows: 10,000
- Passes: 6,671
- Failures: 3,329
- Failure rate: 33.29%

## Preprocess Data

```bash
python src/preprocess.py
```

This creates:

- `data/features.csv`
- `data/target.csv`
- `models/scaler.pkl`

## Train Models

```bash
python src/train.py
```

Training runs:

- LogisticRegression
- RandomForestClassifier
- XGBClassifier tuned with Optuna for 50 trials

Saved artifacts:

- `models/best_model.pkl`
- `models/scaler.pkl`
- `models/feature_names.pkl`
- `models/model_meta.json`
- `models/model_comparison.csv`

## Latest Model Results

| Model | Precision | Recall | F1 | AUC-ROC |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.3863 | 0.5255 | 0.4453 | 0.5891 |
| RandomForest | 0.4631 | 0.1036 | 0.1693 | 0.5747 |
| XGBoost | 0.4011 | 0.5420 | 0.4610 | 0.5940 |

Best model: XGBoost.

Best XGBoost parameters:

```json
{
  "max_depth": 3,
  "n_estimators": 351,
  "learning_rate": 0.011328121569359008,
  "subsample": 0.8763328603639637,
  "colsample_bytree": 0.8137292562199006
}
```

## Run SHAP Evaluation

```bash
python src/evaluate.py
```

This creates:

- `reports/shap_summary.png`
- `reports/shap_waterfall.png`

Latest top SHAP drivers:

- `prior_failure_rate`
- `branch_risk`
- `is_late_night`
- `files_changed`
- `hour_of_commit`

## Start API And Web UI

```bash
uvicorn api.main:app --reload
```

Open:

```text
http://localhost:8000/
```

Useful endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict`
- `POST /predict-log`
- `GET /docs`

## Demo Frontend

The web UI includes three demo paths:

- Preset Log: loads a pre-built CI failure log and sends it through the log parser and model.
- Custom Log: upload or paste a `.log` or `.txt` file, then predict from extracted metadata.
- Manual Fields: directly edit commit metadata and run the predictor.

The log demo extracts branch, language, commit time, diff size, commit message length, author ID, and rough historical risk signals before calling the same trained model pipeline.

## Sample Request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"author_id":7,"files_changed":18,"lines_added":450,"lines_deleted":10,"commit_msg_length":8,"hour_of_commit":3,"day_of_week":6,"branch":"hotfix","language":"Java","prior_failure_rate":0.65}'
```

## Sample Response

```json
{
  "prediction": "FAIL",
  "confidence": 0.6926,
  "risk_level": "medium",
  "top_risk_factors": [
    { "feature": "prior_failure_rate", "impact": 0.5007 },
    { "feature": "lines_change_ratio", "impact": -0.2926 },
    { "feature": "branch_risk", "impact": 0.1955 }
  ]
}
```

## Sample Log Request

```bash
curl -X POST http://localhost:8000/predict-log \
  -H "Content-Type: application/json" \
  -d '{"log_text":"author_id: 7\nbranch: hotfix/payment-timeout\nlanguage: Java\ncommit_time: 2026-05-10T03:12:00+00:00\ncommit message length: 8\nfiles changed: 18\nlines added: 450\nlines deleted: 10\n[ERROR] Build failure"}'
```

## End-To-End Run

```bash
python src/generate_data.py
python src/preprocess.py
python src/train.py
python src/evaluate.py
uvicorn api.main:app --reload
```

## Notes

The current dataset is synthetic and intentionally correlated with realistic CI risk factors. The model is suitable as a demo pre-build gate, not as a production decision system without validation on real CI/CD data.
