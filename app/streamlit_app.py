# travel app: flight price, hotel recommendation and gender prediction
# run from the repo root with: streamlit run app/streamlit_app.py

from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
API_URL = "http://localhost:5000/predict"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CABINS = ["economic", "premium", "firstClass"]
AGENCIES = ["Rainbow", "CloudFy", "FlyingDrops"]


@st.cache_data
def load_data():
    users = pd.read_csv(ROOT / "data" / "users.csv")
    flights = pd.read_csv(ROOT / "data" / "flights.csv")
    hotels = pd.read_csv(ROOT / "data" / "hotels.csv")
    hotels["date"] = pd.to_datetime(hotels["date"], format="%m/%d/%Y")
    return users, flights, hotels


@st.cache_resource
def load_model(name):
    return joblib.load(ROOT / "models" / name)


def flight_page():
    st.title("Flight price predictor")

    distance = st.number_input("Distance", min_value=1.0, value=500.0, step=10.0)
    month = st.selectbox("Month", list(range(1, 13)))
    day_name = st.selectbox("Day of week", DAYS)
    flight_type = st.selectbox("Cabin", CABINS)
    agency = st.selectbox("Agency", AGENCIES)

    if st.button("Predict price"):
        payload = {
            "distance": distance,
            "month": month,
            "dayofweek": DAYS.index(day_name),
            "flightType": flight_type,
            "agency": agency,
        }
        try:
            r = requests.post(API_URL, json=payload, timeout=10)
            data = r.json()
        except requests.exceptions.RequestException:
            st.error("cannot reach the API, is it running on port 5000?")
            return
        if r.status_code == 200:
            st.success(f"Predicted price: {data['predicted_price']}")
            if "note" in data:
                st.warning(data["note"])
        else:
            st.error(data.get("error", "request failed"))


# build one model input row from the user's past bookings
def user_row(bundle, user, past, origin, cabin, agency):
    share = past["name"].value_counts(normalize=True)
    row = {
        "origin": origin,
        "flightType": cabin,
        "agency": agency,
        "gender": user["gender"],
        "age": user["age"],
        "prior_bookings": len(past),
    }
    for hotel in bundle["hotels"]:
        row["hist_" + hotel] = share.get(hotel, 0.0)
    return pd.DataFrame([row])[bundle["cat_features"] + bundle["num_features"]]


# rank hotels and drop the one in the departure city
def recommend_top3(bundle, row, origin):
    model = bundle["model"]
    score = pd.Series(model.predict_proba(row)[0], index=model.classes_)
    score = score.reindex(bundle["hotels"], fill_value=0)
    score += 1e-9 * pd.Series(bundle["popularity"])
    keep = [h for h in bundle["hotels"] if bundle["hotel_city"][h] != origin]
    return score[keep].nlargest(3)


def hotel_page():
    st.title("Hotel recommendation")
    users, flights, hotels = load_data()
    bundle = load_model("hotel_recommender.joblib")

    code = st.selectbox("User code", sorted(hotels["userCode"].unique()))
    user = users.set_index("code").loc[code]
    past = hotels[hotels["userCode"] == code]
    st.write(f"{user['name']} | age {user['age']} | {len(past)} past bookings")

    origin = st.selectbox("Flying from", sorted(flights["from"].unique()))
    cabin = st.selectbox("Cabin", CABINS)
    agency = st.selectbox("Agency", AGENCIES)

    if st.button("Recommend hotels"):
        row = user_row(bundle, user, past, origin, cabin, agency)
        info = hotels.groupby("name")[["place", "price"]].first()
        top = recommend_top3(bundle, row, origin)

        st.subheader("Top 3 hotels")
        table = info.loc[top.index].rename(columns={"place": "city", "price": "price per day"})
        table["model score"] = top.round(3)
        st.dataframe(table)
        st.bar_chart(top)
        st.caption(
            "Weak ranking: in testing, the booked hotel was in the top 3 for 35.1% "
            "of cases, below random chance (37.5%). Treat these as suggestions only."
        )

    st.subheader("This user's past bookings")
    st.bar_chart(past["name"].value_counts())

    st.subheader("All users: bookings per hotel")
    st.bar_chart(hotels["name"].value_counts())

    st.subheader("Price per day by hotel")
    st.bar_chart(hotels.groupby("name")["price"].mean())

    st.subheader("Bookings per month")
    st.line_chart(hotels.groupby(hotels["date"].dt.strftime("%Y-%m")).size())


def gender_page():
    st.title("Gender prediction from first name")
    model = load_model("gender_model.joblib")
    name = st.text_input("First name")

    if st.button("Predict gender"):
        words = name.strip().lower().split()
        if not words:
            st.error("enter a name")
            return
        proba = pd.Series(model.predict_proba([words[0]])[0], index=model.classes_)
        st.success(f"Predicted: {proba.idxmax()}")
        st.bar_chart(proba)
        st.caption("Low accuracy (53% in testing). This is a demo, not a reliable result.")


PAGES = {
    "Flight price": flight_page,
    "Hotel recommendation": hotel_page,
    "Gender prediction": gender_page,
}

choice = st.sidebar.radio("Page", list(PAGES))
PAGES[choice]()
