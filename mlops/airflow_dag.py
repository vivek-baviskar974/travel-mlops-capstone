# airflow dag: check flights data, train and log in mlflow, verify saved model

from datetime import datetime

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator

REPO = "/opt/airflow/repo"
# use the separate train venv, not airflow's python
PY = "/opt/airflow/train-venv/bin/python"

# manual trigger only, no schedule
with DAG(
    dag_id="flight_price_training",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
) as dag:

    # verify flights.csv exists and has required columns
    check_data = BashOperator(
        task_id="check_data",
        bash_command=(
            f'cd {REPO} && {PY} -c "'
            "import pandas as pd; "
            "df = pd.read_csv('data/flights.csv'); "
            "need = {'distance','date','flightType','agency','price','travelCode'}; "
            "assert need.issubset(df.columns), 'missing columns'; "
            "assert len(df) > 0, 'empty csv'; "
            "print('rows:', len(df))"
            '"'
        ),
    )

    # cd to repo root first so mlflow.db and mlruns land there
    train_model = BashOperator(
        task_id="train_model",
        bash_command=f"cd {REPO} && {PY} mlops/mlflow_tracking.py",
    )

    # make sure the saved model loads and predicts a positive price
    check_model = BashOperator(
        task_id="check_model",
        bash_command=(
            f'cd {REPO} && {PY} -c "'
            "import joblib, pandas as pd; "
            "m = joblib.load('models/flight_price_model.joblib'); "
            "x = pd.DataFrame([{'distance':500,'month':1,'dayofweek':5,'flightType':'economic','agency':'CloudFy'}]); "
            "p = float(m.predict(x)[0]); "
            "assert p > 0, f'bad price: {p}'; "
            "print('sample price:', round(p, 2))"
            '"'
        ),
    )

    check_data >> train_model >> check_model