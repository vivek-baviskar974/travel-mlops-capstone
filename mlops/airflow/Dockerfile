FROM apache/airflow:3.4.1-python3.13

# only the training packages, not the whole repo
COPY mlops/requirements-train.txt /tmp/requirements-train.txt

# separate venv so airflow packages dont clash with my pins
RUN python -m venv /opt/airflow/train-venv && /opt/airflow/train-venv/bin/pip install --no-cache-dir -r /tmp/requirements-train.txt