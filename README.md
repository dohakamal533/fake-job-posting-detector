# Fake Job Posting Detection (Lab 9)

A Streamlit web app with secure signup/login and a small dashboard that flags suspicious job postings.
It uses **synthetic dummy data** and a simple TF-IDF + Logistic Regression model for demonstration.

## Features
- **Authentication:** signup and login backed by SQLite
  - Passwords hashed with **bcrypt** (never stored in plain text)
  - Input validation: username format, email format, password strength, duplicate checks
  - Parameterised SQL queries and a login attempt limit per session
- **Dashboard:** Home, Data Overview (charts, filters, stats) and Prediction pages

## Project structure
| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, dummy data, model, and dashboard pages |
| `auth.py` | Validation, bcrypt hashing, signup/login logic |
| `database.py` | SQLite connection and user queries |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes the local database, caches, and secrets |

## Setup
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
The `users.db` file is created automatically on first run.

## Password rules
At least 8 characters with an uppercase letter, lowercase letter, number, and special character.

## Notes
- The data and model are dummy and not suitable for real-world decisions.
- To use real data, replace `make_dummy_data()` in `app.py` with a loader for a dataset such as the
  Kaggle "Real / Fake Job Posting Prediction" dataset.
