# Appointment No-Show Prediction

An end-to-end machine learning project that predicts whether a patient will miss a medical appointment, served through a REST API with every prediction stored in a database.

**Stack:** Python, pandas, scikit-learn, SQLite, FastAPI, Pydantic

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

- The no-show rate is **20.2%**, so the classes are imbalanced and accuracy alone is misleading.
- No-show rate rises with waiting time: **22.9%** for 1-3 days up to **33.0%** for 30+ days.
- Patients who received an SMS reminder no-show *more* often (27.6% vs 16.7%). This is a confounder: reminders are only sent for appointments booked 3 or more days ahead, so the longer wait explains the difference, not the SMS.

## Model

Logistic regression (`class_weight="balanced"`) on one-hot encoded features, 80/20 stratified split.

| Metric (test set, no-show class) | Value |
|---|---|
| ROC-AUC | 0.669 |
| Recall | 0.58 |
| Precision | 0.31 |

A model that always predicts "attended" reaches about 80% accuracy but catches no no-shows, so recall and ROC-AUC are used instead. The current model is a simple baseline: it finds about 58% of no-shows, and about 31% of the patients it flags really miss the appointment (against a 20% base rate). Stronger models and extra features are the next step.

## Project structure

```
data/        raw and cleaned data, predictions.db (git-ignored)
models/      trained model and column layout (joblib)
src/
  etl.py        cleaning and feature creation
  eda.py        exploratory analysis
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
uvicorn src.main:app --reload
```

Interactive API docs: http://127.0.0.1:8000/docs

## API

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

## Roadmap

- [x] Data cleaning and exploratory analysis
- [x] Baseline model and evaluation
- [x] FastAPI service with Pydantic validation and SQLite logging
- [ ] Compare stronger models (Random Forest, gradient boosting)
- [ ] Unit tests (pytest)
- [ ] Docker
- [ ] Streamlit dashboard
- [ ] PostgreSQL and cloud deployment