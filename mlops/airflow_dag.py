from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator

# manual trigger only, no schedule
with DAG(
    dag_id="flight_price_training",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:

    # cd to repo root first so mlflow.db and mlruns land there
    # uses the separate train venv, not airflow's python
    train = BashOperator(
        task_id="train_model",
        bash_command="cd /opt/airflow/repo && /opt/airflow/train-venv/bin/python mlops/mlflow_tracking.py",
    )