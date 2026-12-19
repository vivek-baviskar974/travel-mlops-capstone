FROM python:3.13-slim

WORKDIR /app

COPY mlops/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app ./app
COPY models ./models

EXPOSE 5000

CMD ["gunicorn", "-b", "0.0.0.0:5000", "app.api:app"]