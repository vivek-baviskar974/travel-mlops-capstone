# small python image
FROM python:3.13-slim

# working folder inside the container
WORKDIR /app

# requirements first, so docker caches the pip install
COPY mlops/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# api code and the trained model
COPY app ./app
# only the flight model, models/ will have more files later
COPY models/flight_price_model.joblib ./models/flight_price_model.joblib

# flask api runs on 5000
EXPOSE 5000

# gunicorn runs the flask app
CMD ["gunicorn", "-b", "0.0.0.0:5000", "app.api:app"]