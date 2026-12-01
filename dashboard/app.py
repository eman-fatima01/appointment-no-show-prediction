"""Streamlit dashboard for the appointment no-show prediction API.

Start the API first (uvicorn src.main:app --reload), then run:
    streamlit run dashboard/app.py
"""

import os
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
BASE_DIR = Path(__file__).resolve().parent.parent
IMAGES_DIR = BASE_DIR / "images"
CLEAN_CSV = BASE_DIR / "data" / "clean.csv"

st.set_page_config(page_title="No-Show Predictor", layout="wide")


@st.cache_data
def load_neighbourhoods() -> list[str]:
    """Neighbourhood names for the dropdown."""
    if CLEAN_CSV.exists():
        names = pd.read_csv(CLEAN_CSV, usecols=["Neighbourhood"])["Neighbourhood"]
        return sorted(names.unique())
    columns = joblib.load(BASE_DIR / "models" / "columns.joblib")
    prefix = "Neighbourhood_"
    return sorted(c.removeprefix(prefix) for c in columns if c.startswith(prefix))


@st.cache_data
def load_summary() -> dict | None:
    """Headline numbers from the cleaned dataset (None if it is not available)."""
    if not CLEAN_CSV.exists():
        return None
    df = pd.read_csv(CLEAN_CSV, usecols=["target"])
    return {"rows": len(df), "no_shows": int(df["target"].sum()), "rate": df["target"].mean()}


st.title("Appointment No-Show Predictor")
st.caption("Estimate the chance that a patient misses an appointment. "
           "Data: Medical Appointment No Shows (Kaggle, CC BY-NC-SA 4.0).")

tab_predict, tab_history, tab_insights = st.tabs(
    ["Predict", "Recent predictions", "Insights"]
)

# ---------------- Predict ----------------
with tab_predict:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.form("appointment_form"):
            st.subheader("Appointment details")
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", min_value=0, max_value=100, value=34)
            gender = c2.selectbox("Gender", ["F", "M"])
            neighbourhood = st.selectbox("Neighbourhood", load_neighbourhoods())
            waiting_days = st.number_input(
                "Days between booking and appointment", min_value=0, max_value=365, value=21
            )
            handcap = st.selectbox("Handicap level", [0, 1, 2, 3, 4])

            c3, c4 = st.columns(2)
            scholarship = c3.checkbox("Scholarship (welfare programme)")
            sms_received = c4.checkbox("Reminder SMS received", value=True)
            c5, c6, c7 = st.columns(3)
            hipertension = c5.checkbox("Hypertension")
            diabetes = c6.checkbox("Diabetes")
            alcoholism = c7.checkbox("Alcoholism")

            submitted = st.form_submit_button("Predict no-show risk", type="primary")

    with right:
        st.subheader("Result")
        if not submitted:
            st.info("Fill in the form and press the button to see the prediction.")
        else:
            payload = {
                "gender": gender,
                "age": int(age),
                "neighbourhood": neighbourhood,
                "scholarship": int(scholarship),
                "hipertension": int(hipertension),
                "diabetes": int(diabetes),
                "alcoholism": int(alcoholism),
                "handcap": int(handcap),
                "sms_received": int(sms_received),
                "waiting_days": int(waiting_days),
            }
            try:
                response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                response.raise_for_status()
                result = response.json()
            except requests.RequestException:
                st.error("Could not reach the API. Start it with: "
                         "uvicorn src.main:app --reload")
            else:
                probability = result["no_show_probability"]
                level = result["risk_level"]
                st.metric("No-show probability", f"{probability:.1%}")
                st.progress(min(max(probability, 0.0), 1.0))
                message = f"{level} risk"
                if level == "High":
                    st.error(message)
                elif level == "Medium":
                    st.warning(message)
                else:
                    st.success(message)
                st.caption("Average no-show rate in the data is about 20%. "
                           "The prediction was saved to the database.")

# ---------------- History ----------------
with tab_history:
    st.subheader("Recent predictions")
    st.caption("Every prediction made through the API is stored in SQLite.")
    try:
        rows = requests.get(f"{API_URL}/predictions", params={"limit": 50}, timeout=10).json()
    except (requests.RequestException, ValueError):
        rows = None
        st.error("Could not reach the API.")
    if rows is not None:
        if not rows:
            st.info("No predictions yet. Make one in the Predict tab.")
        else:
            table = pd.DataFrame(rows).rename(
                columns={
                    "created_at": "Time (UTC)",
                    "age": "Age",
                    "gender": "Gender",
                    "neighbourhood": "Neighbourhood",
                    "waiting_days": "Waiting days",
                    "sms_received": "SMS",
                    "no_show_probability": "Probability",
                    "risk_level": "Risk",
                }
            ).drop(columns=["id"])
            st.dataframe(table, width="stretch", hide_index=True)

# ---------------- Insights ----------------
with tab_insights:
    summary = load_summary()
    if summary:
        k1, k2, k3 = st.columns(3)
        k1.metric("Appointments analysed", f"{summary['rows']:,}")
        k2.metric("No-shows", f"{summary['no_shows']:,}")
        k3.metric("No-show rate", f"{summary['rate']:.1%}")

    st.subheader("What the data shows")
    chart_files = [
        ("no_show_by_waiting_time.png", "The longer the wait, the more patients miss the appointment."),
        ("sms_vs_waiting_time.png", "SMS reminders are only sent for appointments 3+ days ahead, "
                                    "so patients are compared at similar waiting times."),
        ("class_balance.png", "No-shows are a minority class, so accuracy alone is misleading."),
    ]
    shown = False
    for filename, caption in chart_files:
        path = IMAGES_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption)
            shown = True
    if not shown:
        st.info("Charts not found. Run: python src/charts.py")

    st.subheader("Model")
    st.write("Logistic regression with balanced class weights. On the held-out test set: "
             "ROC-AUC 0.67, recall 0.58 and precision 0.31 for the no-show class. "
             "This is a baseline model.")