# train, log, and compare flight price models in mlflow; register the chosen random forest

import joblib
from pathlib import Path
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "flights.csv")
dt = pd.to_datetime(df["date"], format="%m/%d/%Y")
df["month"] = dt.dt.month
df["dayofweek"] = dt.dt.day_of_week

features = ["distance", "month", "dayofweek", "flightType", "agency"]
target = "price"

# split by travelCode so outbound and return legs stay in the same set
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(df, df[target], df["travelCode"]))

X_train = df.iloc[train_idx][features].copy()
y_train = df.iloc[train_idx][target].copy()
X_test = df.iloc[test_idx][features].copy()
y_test = df.iloc[test_idx][target].copy()

prep = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["flightType", "agency"]),
        ("num", "passthrough", ["distance", "month", "dayofweek"]),
    ]
)

models = {
    "LinearRegression": (LinearRegression(), {"model_type": "linear"}),
    "RandomForest_Tuned": (
        RandomForestRegressor(
            n_estimators=80, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        {"n_estimators": 80, "max_depth": 14, "min_samples_leaf": 5},
    ),
    "HistGradientBoosting": (
        HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, max_depth=10, random_state=42
        ),
        {"max_iter": 200, "learning_rate": 0.08, "max_depth": 10},
    ),
}

mlflow.set_experiment("flight-price-regression")

# fit, evaluate, and log each model run
for name, (estimator, params) in models.items():
    pipe = Pipeline([("prep", prep), ("model", estimator)])
    with mlflow.start_run(run_name=name):
        pipe.fit(X_train, y_train)
        # overwrite the serving model only with the chosen random forest
        if name == "RandomForest_Tuned":
            (ROOT / "models").mkdir(exist_ok=True)
            joblib.dump(pipe, ROOT / "models" / "flight_price_model.joblib", compress=3)
        preds = pipe.predict(X_test)

        r2 = round(r2_score(y_test, preds), 4)
        mae = round(mean_absolute_error(y_test, preds), 2)
        rmse = round(root_mean_squared_error(y_test, preds), 2)

        mlflow.log_params(params)
        mlflow.log_param("split", "GroupShuffleSplit_travelCode_80_20")
        mlflow.log_param("features", ",".join(features))
        mlflow.log_metrics({"R2": r2, "MAE": mae, "RMSE": rmse})

        # register only the chosen random forest model; allow tree types for skops loading
        reg_name = "flight-price-model" if name == "RandomForest_Tuned" else None
        mlflow.sklearn.log_model(
            pipe,
            name="model",
            registered_model_name=reg_name,
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
            ],
        )

        print(f"{name}: R2={r2} | MAE={mae} | RMSE={rmse}")