# Travel ML & MLOps Capstone

End-to-end travel analytics and MLOps project built on the `users.csv`, `flights.csv`, and `hotels.csv` datasets. Covers flight price regression, gender classification, a hotel recommendation app, and the full MLOps stack around the regression model.

## Repo Structure
- `data/` — raw CSV datasets (`users.csv`, `flights.csv`, `hotels.csv`)
- `notebooks/` — 3 individual Colab notebooks (Regression, Classification, Hotel Recommender)
- `models/` — saved model artifacts (`.joblib`)
- `app/` — Flask REST API (`api.py`) and Streamlit recommender UI (`streamlit_app.py`)
- `mlops/` — `Dockerfile`, Kubernetes `deployment.yml`, `mlflow_tracking.py`, `airflow_dag.py`, `Jenkinsfile`

## Running the Notebooks
1. Open any notebook link from the submission folder.
2. Click **Copy to Drive** to run it in your own Colab environment.
3. Click **Runtime → Restart and run all**. Datasets load directly from this repo's `data/` folder via GitHub raw URLs.

## Status
Work in progress — final model metrics, API endpoints, and MLOps screenshots will be updated as each stage completes.
