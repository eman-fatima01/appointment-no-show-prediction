# Appointment No-Show Prediction

An end-to-end machine learning project that predicts whether a patient will miss a medical appointment. The model is served through a REST API, every prediction is stored in a database, and a Streamlit dashboard sits on top.

**Stack:** Python, pandas, scikit-learn, SQLite, FastAPI, Pydantic, Streamlit, pytest, Docker

## Problem

Missed appointments waste clinic time and delay care for other patients. About 1 in 5 patients in this dataset does not show up. The goal is to estimate the no-show probability of an appointment so a clinic can focus reminders on the riskiest bookings.

## Dataset

[Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) by Joni Hoppen on Kaggle (110,527 appointments, Brazil, 2016). Licensed under CC BY-NC-SA 4.0.

## Data cleaning

`src/etl.py` produces `data/clean.csv` (110,514 rows):
- Removed 8 rows with impossible ages (1 negative, 7 above 100).
- Removed 5 rows where the appointment date was before the booking date.
- Created `waiting_days` (days between booking and appointment).
- Created the target: `1` = no-show, `0` = attended.
- Dropped identifiers and raw dates to avoid noise and data leakage.

## Key findings (EDA)

**The classes are imbalanced.** The no-show rate is 20.2%, so accuracy alone is misleading: a model that always predicts "attended" scores about 80% and catches no no-shows.

![Class balance](images/class_balance.png)

**Waiting time matters.** The no-show rate rises from 22.9% (1-3 days) to 33.0% (30+ days).

![No-show rate by waiting time](images/no_show_by_waiting_time.png)

**SMS reminders look harmful at first glance** (27.6% no-show with SMS vs 16.7% without). The raw comparison is misleading: reminders are only sent for appointments booked 3 or more days ahead, and longer waits mean more no-shows. The chart below compares patients with similar waiting times.

![SMS vs waiting time](images/sms_vs_waiting_time.png)

## Model

Logistic regression (`class_weight="balanced"`) on one-hot encoded features, 80/20 stratified split.

| Metric (test set, no-show class) | Value |
|---|---|
| ROC-AUC | 0.669 |
| Recall | 0.58 |
| Precision | 0.31 |

The model finds about 58% of no-shows, and about 31% of the patients it flags really miss the appointment (against a 20% base rate). It is a simple baseline; stronger models and extra features are the next step.

## Project structure

```
data/         raw and cleaned data, predictions.db (git-ignored)
models/       trained model and column layout (joblib)
images/       charts used in this README and the dashboard
dashboard/    Streamlit app
tests/        pytest tests for the API
src/
  etl.py        cleaning and feature creation
  eda.py        exploratory analysis
  charts.py     chart generation
  train.py      training and evaluation
  schemas.py    Pydantic request/response models
  database.py   SQLite storage
  main.py       FastAPI application
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
python -m pip install -r requirements.txt
```

Download `KaggleV2-May-2016.csv` into `data/`, then:

```bash
python src/etl.py
python src/train.py
python src/charts.py
```

## Run the API

```bash
uvicorn src.main:app --reload
```

Interactive API docs: http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service status |
| POST | `/predict` | Returns no-show probability, prediction and risk level (Low / Medium / High); saves the result |
| GET | `/predictions?limit=20` | Most recent saved predictions |

Example request body for `/predict`:

```json
{
  "gender": "F",
  "age": 34,
  "neighbourhood": "JARDIM CAMBURI",
  "scholarship": 0,
  "hipertension": 0,
  "diabetes": 0,
  "alcoholism": 0,
  "handcap": 0,
  "sms_received": 1,
  "waiting_days": 21
}
```

Invalid input (for example a negative age) is rejected automatically with a 422 error.

## Run the dashboard

With the API running in one terminal, in a second terminal:

```bash
python -m pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py
```

The dashboard has three tabs: a prediction form, the history of saved predictions, and the key insights from the data.

## Tests

```bash
python -m pip install -r requirements-dev.txt
pytest
```

The tests use a temporary database, so they never touch real predictions.

## Docker

```bash
docker build -t appointment-no-show .
docker run -p 8000:8000 -v "$(pwd)/data:/app/data" appointment-no-show
```

The mounted `data/` folder keeps `predictions.db` after the container stops.

## Roadmap

- [x] Data cleaning and exploratory analysis
- [x] Baseline model and evaluation
- [x] FastAPI service with Pydantic validation and SQLite logging
- [x] Unit tests (pytest)
- [x] Docker
- [x] Streamlit dashboard
- [ ] Compare stronger models (Random Forest, gradient boosting)
- [ ] PostgreSQL and cloud deployment