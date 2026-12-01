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

# (text colour, background, border) for each risk level
RISK_STYLES = {
    "High": ("#C2410C", "#FFF4EC", "#F5C9AD"),
    "Medium": ("#B45309", "#FFFBEB", "#F3DDA3"),
    "Low": ("#0B7A75", "#E6F2F1", "#B7DAD7"),
}
RISK_ADVICE = {
    "High": "Consider a phone call or an extra reminder for this patient.",
    "Medium": "A reminder message is recommended.",
    "Low": "No extra action needed.",
}

st.set_page_config(page_title="No-Show Predictor", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; max-width: 1200px;}
    h1 {font-weight: 700; letter-spacing: -0.02em;}
    div[data-testid="stForm"] {
        background: #FFFFFF; border: 1px solid #E3E8EE;
        border-radius: 14px; padding: 24px;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF; border: 1px solid #E3E8EE;
        border-radius: 14px; padding: 16px 20px;
    }
    .result-card {border-radius: 14px; padding: 24px;}
    .result-label {font-size: 0.85rem; font-weight: 500; color: #5B6B7F;}
    .result-value {font-size: 3rem; font-weight: 700; line-height: 1.1; margin: 4px 0 12px;}
    .bar {height: 10px; background: rgba(15, 27, 45, 0.08); border-radius: 5px; margin-bottom: 16px;}
    .bar div {height: 100%; border-radius: 5px;}
    .badge {display: inline-block; color: #FFFFFF; font-weight: 600; font-size: 0.9rem;
            padding: 4px 14px; border-radius: 999px;}
    .advice {margin: 14px 0 0; font-size: 0.95rem; color: #0F1B2D;}
    .placeholder {border: 1px dashed #C9D3DD; border-radius: 14px; padding: 40px 24px;
                  text-align: center; color: #5B6B7F;}
    .footer {margin-top: 2rem; font-size: 0.8rem; color: #5B6B7F;}
    </style>
    """,
    unsafe_allow_html=True,
)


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


def result_card(probability: float, level: str) -> str:
    color, background, border = RISK_STYLES[level]
    width = min(max(probability, 0.0), 1.0) * 100
    return f"""
    <div class="result-card" style="background:{background}; border:1px solid {border}">
        <div class="result-label">No-show probability</div>
        <div class="result-value" style="color:{color}">{probability:.1%}</div>
        <div class="bar"><div style="width:{width:.1f}%; background:{color}"></div></div>
        <span class="badge" style="background:{color}">{level} risk</span>
        <p class="advice">{RISK_ADVICE[level]}</p>
    </div>
    """


st.title("Appointment No-Show Predictor")
st.caption("Estimate the chance that a patient misses an appointment.")

tab_predict, tab_history, tab_insights = st.tabs(
    ["Predict", "Recent predictions", "Insights"]
)

# ---------------- Predict ----------------
with tab_predict:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.form("appointment_form", border=False):
            st.subheader("Appointment details")
            c1, c2 = st.columns(2)
            age = c1.number_input("Age", min_value=0, max_value=100, value=34)
            gender = c2.selectbox("Gender", ["F", "M"])
            neighbourhood = st.selectbox("Neighbourhood", load_neighbourhoods())
            c8, c9 = st.columns(2)
            waiting_days = c8.number_input(
                "Days between booking and appointment", min_value=0, max_value=365, value=21
            )
            handcap = c9.selectbox("Handicap level", [0, 1, 2, 3, 4])

            c3, c4 = st.columns(2)
            scholarship = c3.checkbox("Scholarship (welfare programme)")
            sms_received = c4.checkbox("Reminder SMS received", value=True)
            c5, c6, c7 = st.columns(3)
            hipertension = c5.checkbox("Hypertension")
            diabetes = c6.checkbox("Diabetes")
            alcoholism = c7.checkbox("Alcoholism")

            submitted = st.form_submit_button("Predict no-show risk", type="primary")

    with right:
        if not submitted:
            st.markdown(
                '<div class="placeholder">Fill in the form and press '
                '<b>Predict no-show risk</b> to see the result.</div>',
                unsafe_allow_html=True,
            )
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
                st.markdown(
                    result_card(result["no_show_probability"], result["risk_level"]),
                    unsafe_allow_html=True,
                )
                st.caption("The average no-show rate in the data is about 20%. "
                           "This prediction was saved to the database.")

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
