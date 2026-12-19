import requests
import streamlit as st

API_URL = "http://localhost:5000/predict"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.title("Flight price predictor")

distance = st.number_input("Distance", min_value=1.0, value=500.0, step=10.0)
month = st.selectbox("Month", list(range(1, 13)))
day_name = st.selectbox("Day of week", DAYS)
flight_type = st.selectbox("Cabin", ["economic", "premium", "firstClass"])
agency = st.selectbox("Agency", ["Rainbow", "CloudFy", "FlyingDrops"])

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
    else:
        if r.status_code == 200:
            st.success(f"Predicted price: {data['predicted_price']}")
            if "note" in data:
                st.warning(data["note"])
        else:
            st.error(data.get("error", "request failed"))