# Travel ML and MLOps

This project uses data about flights, hotels and users. It predicts flight prices, guesses gender from a first name and suggests hotels.

## Results

- Flight price (Random Forest): R2 0.9113, MAE 61.05, RMSE 108.11
- Gender (Logistic Regression): accuracy 0.530, macro F1 0.519
- Hotel suggestions: top 3 hit rate 0.3509

The flight price model works well. The other two are weak. The hotel one is below random chance (0.375), so treat its output only as a suggestion.

In MLflow I compared three flight price models. Linear Regression had R2 0.7754. Gradient Boosting and Random Forest both had 0.9113, but Random Forest had the lower MAE, so I used it.

## Folders

- data - the three CSV files
- notebooks - one notebook for each model
- models - saved models
- app - Flask API and Streamlit app
- mlops - Docker, Kubernetes, Airflow, Jenkins and MLflow files
- docs/screenshots - screenshots of everything running

## Setup

Python 3.13, Windows Command Prompt.

```
git clone https://github.com/vivek-baviskar974/travel-mlops-capstone.git
cd travel-mlops-capstone
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

The notebooks also run in Google Colab with Runtime > Run all.

## Run the API

```
python app\api.py
```

Test it from a second terminal:

```
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d "{\"distance\":500,\"month\":6,\"dayofweek\":2,\"flightType\":\"economic\",\"agency\":\"Rainbow\"}"
```

dayofweek goes from 0 (Monday) to 6 (Sunday). There is also a /health route.

## Run the Streamlit app

Keep the API running, then:

```
streamlit run app\streamlit_app.py
```

It has pages for flight price, hotel suggestions and gender.

## MLflow

```
python mlops\mlflow_tracking.py
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Running the script also saves the flight model again and adds a new version in the registry.

## Docker

```
docker build -f mlops/Dockerfile -t travel-flight-api:latest .
docker run -d --name flight-api-container -p 5000:5000 travel-flight-api:latest
```

## Kubernetes

I used Docker Desktop. After building the image, copy it into the cluster and deploy:

```
docker save travel-flight-api:latest | docker exec -i desktop-control-plane ctr -n k8s.io images import -
kubectl apply -f mlops/deployment.yml
kubectl rollout restart deployment flight-price-api
kubectl port-forward service/flight-price-service 5000:5000
```

To scale:

```
kubectl scale deployment flight-price-api --replicas=3
```

## Airflow

Run these from the project folder:

```
docker build -f mlops/airflow/Dockerfile -t airflow-train:latest .
docker run -d --name airflow -p 8080:8080 -v "%cd%:/opt/airflow/repo" -e AIRFLOW__CORE__DAGS_FOLDER=/opt/airflow/repo/mlops -e AIRFLOW__CORE__LOAD_EXAMPLES=false airflow-train:latest standalone
```

Open http://localhost:8080. The login password is shown in `docker logs airflow`.

The DAG is flight_price_training. I start it by hand. It checks the data, trains the model and then checks the saved model.

## Jenkins

Stop Airflow first, because both use port 8080.

```
docker stop airflow
docker build -t jenkins-docker:latest mlops/jenkins
docker run -d --name jenkins --user root -p 8080:8080 -p 50000:50000 -v jenkins_home:/var/jenkins_home -v /var/run/docker.sock:/var/run/docker.sock jenkins-docker:latest
docker exec jenkins cat /var/jenkins_home/secrets/initialAdminPassword
```

Create a Pipeline job from this GitHub repo, with branch main and script path mlops/Jenkinsfile.

The pipeline builds the image, tests one prediction and starts the API on port 5002.
