"""Fake Job Posting Detection - Streamlit app (Lab 9).

Run with:  streamlit run app.py
Note: the model and data are DUMMY (synthetic) and for demonstration only.
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import auth
import database

st.set_page_config(page_title="Fake Job Posting Detector", page_icon="🕵️", layout="wide")
database.init_db()

MAX_ATTEMPTS = 5

# ---------------------------------------------------------------- dummy data
REAL_TITLES = ["Software Engineer", "Data Analyst", "Accountant", "Nurse",
               "Marketing Manager", "Teacher", "Mechanical Engineer", "HR Officer"]
FAKE_TITLES = ["Work From Home Agent", "Data Entry Clerk - Instant Pay",
               "Easy Money Assistant", "Package Handler (Home)", "Online Survey Typist"]
REAL_TEXT = [
    "We are looking for a candidate with a relevant degree and 2+ years of experience.",
    "Join our team at an established company. Competitive salary and health benefits.",
    "Responsibilities include collaborating with teams and meeting project deadlines.",
    "Apply through our official careers page. Interviews will be held on site or via video.",
]
FAKE_TEXT = [
    "Earn $5000 weekly from home! No experience needed. Pay a small registration fee to start.",
    "URGENT hiring!!! Send your bank details and CNIC copy to get started immediately.",
    "Guaranteed income, no interview. Contact us on WhatsApp only to receive your offer letter.",
    "Limited slots. Deposit a refundable security fee today and start earning right away.",
]
EMP_TYPES = ["Full-time", "Part-time", "Contract", "Internship"]


@st.cache_data
def make_dummy_data(n: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        fake = rng.random() < 0.3
        titles, texts = (FAKE_TITLES, FAKE_TEXT) if fake else (REAL_TITLES, REAL_TEXT)
        desc = " ".join(rng.choice(texts, size=2, replace=False))
        rows.append({
            "job_id": i + 1,
            "title": rng.choice(titles),
            "description": desc,
            "employment_type": rng.choice(EMP_TYPES, p=[0.45, 0.2, 0.2, 0.15]),
            "has_company_logo": int(rng.random() < (0.2 if fake else 0.8)),
            "salary_listed": int(rng.random() < (0.3 if fake else 0.6)),
            "fraudulent": int(fake),
        })
    return pd.DataFrame(rows)


@st.cache_resource
def train_model():
    df = make_dummy_data()
    text = df["title"] + " " + df["description"]
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
        LogisticRegression(max_iter=1000),
    )
    model.fit(text, df["fraudulent"])
    return model


# ---------------------------------------------------------------- auth pages
def auth_page() -> None:
    st.title("🕵️ Fake Job Posting Detector")
    st.caption("Please log in or create an account to continue.")
    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")
        if submitted:
            attempts = st.session_state.get("failed_attempts", 0)
            if attempts >= MAX_ATTEMPTS:
                st.error("Too many failed attempts. Please refresh the page and try again later.")
            else:
                ok, msg, user = auth.login(username, password)
                if ok:
                    st.session_state.user = user
                    st.session_state.failed_attempts = 0
                    st.rerun()
                st.session_state.failed_attempts = attempts + 1
                st.error(msg)

    with signup_tab:
        with st.form("signup_form"):
            new_user = st.text_input("Username", key="su_user")
            new_email = st.text_input("Email", key="su_email")
            new_pw = st.text_input("Password", type="password", key="su_pw",
                                   help="8+ chars with upper, lower, number and special character.")
            confirm = st.text_input("Confirm password", type="password", key="su_confirm")
            submitted = st.form_submit_button("Create account")
        if submitted:
            ok, msg = auth.signup(new_user, new_email, new_pw, confirm)
            (st.success if ok else st.error)(msg)


# ---------------------------------------------------------------- dashboard pages
def home_page() -> None:
    st.title("🏠 Home")
    st.write(f"Welcome, **{st.session_state.user['username']}**!")
    st.write(
        "Online job scams trick people into paying fees or sharing sensitive data. "
        "This app demonstrates how a text classifier can flag suspicious job postings."
    )
    df = make_dummy_data()
    c1, c2, c3 = st.columns(3)
    c1.metric("Postings in dataset", len(df))
    c2.metric("Fake postings", int(df["fraudulent"].sum()))
    c3.metric("Fake rate", f"{df['fraudulent'].mean():.0%}")
    st.subheader("Common warning signs")
    st.markdown(
        "- Asks for money, fees or deposits\n"
        "- Requests bank or ID details up front\n"
        "- Guaranteed income with no interview\n"
        "- Contact via WhatsApp or personal email only\n"
        "- Urgent, all-caps wording and no company logo"
    )
    st.info("Data and model here are synthetic dummy data for a lab demo.")


def overview_page() -> None:
    st.title("📊 Data Overview")
    df = make_dummy_data()

    label = df["fraudulent"].map({0: "Real", 1: "Fake"})
    left, right = st.columns(2)
    with left:
        st.subheader("Real vs fake")
        st.bar_chart(label.value_counts())
    with right:
        st.subheader("Fake postings by employment type")
        st.bar_chart(df.groupby("employment_type")["fraudulent"].sum())

    st.subheader("Browse the data")
    choice = st.selectbox("Filter", ["All", "Real only", "Fake only"])
    shown = {"All": df, "Real only": df[df.fraudulent == 0], "Fake only": df[df.fraudulent == 1]}[choice]
    st.dataframe(shown, use_container_width=True, hide_index=True)
    st.subheader("Summary statistics")
    st.dataframe(df[["has_company_logo", "salary_listed", "fraudulent"]].describe())


def prediction_page() -> None:
    st.title("🔍 Prediction")
    st.write("Paste a job posting to estimate whether it looks fake.")
    with st.form("predict_form"):
        title = st.text_input("Job title", max_chars=120)
        description = st.text_area("Job description", height=180, max_chars=3000)
        submitted = st.form_submit_button("Analyze")
    if not submitted:
        return
    if not title.strip() or len(description.strip()) < 20:
        st.error("Please enter a title and a description of at least 20 characters.")
        return

    prob = float(train_model().predict_proba([f"{title} {description}"])[0][1])
    st.progress(prob, text=f"Fake probability: {prob:.0%}")
    if prob >= 0.5:
        st.error("⚠️ This posting looks suspicious. Verify the company before sharing any details.")
    else:
        st.success("✅ This posting looks legitimate (still verify the employer independently).")
    st.caption("Dummy model trained on synthetic data - not for real-world decisions.")


# ---------------------------------------------------------------- main
def main() -> None:
    if "user" not in st.session_state:
        auth_page()
        return

    pages = {"🏠 Home": home_page, "📊 Data Overview": overview_page, "🔍 Prediction": prediction_page}
    with st.sidebar:
        st.write(f"Logged in as **{st.session_state.user['username']}**")
        page = st.radio("Navigation", list(pages))
        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()
    pages[page]()


main()
