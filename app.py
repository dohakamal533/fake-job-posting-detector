
"""Fake Job Posting Detector - Real Kaggle Dataset"""

import pandas as pd
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

import auth
import database

st.set_page_config(
    page_title="Fake Job Posting Detector",
    page_icon="🕵️",
    layout="wide"
)

database.init_db()

MAX_ATTEMPTS = 5

DATA_URL = (
    "https://huggingface.co/datasets/victor/"
    "real-or-fake-fake-jobposting-prediction/"
    "resolve/main/fake_job_postings.csv"
)

@st.cache_data
def load_dataset():
    df = pd.read_csv(DATA_URL, low_memory=False)
    return df


def prepare_text(df):
    columns = [
        "title",
        "company_profile",
        "description",
        "requirements",
        "benefits"
    ]

    for col in columns:
        if col not in df.columns:
            df[col] = ""

    return df[columns].fillna("").astype(str).agg(" ".join, axis=1)


@st.cache_resource
def train_model():
    df = load_dataset()

    X = prepare_text(df)
    y = df["fraudulent"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = make_pipeline(
        TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2
        ),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, y_test, predictions


def auth_page():
    st.title("🕵️ Fake Job Posting Detector")
    st.caption("Please log in or create an account.")

    login_tab, signup_tab = st.tabs(["Log in", "Sign up"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log in")

        if submitted:
            attempts = st.session_state.get("failed_attempts", 0)

            if attempts >= MAX_ATTEMPTS:
                st.error("Too many failed attempts.")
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
            new_pw = st.text_input(
                "Password", type="password", key="su_pw"
            )
            confirm = st.text_input(
                "Confirm password", type="password", key="su_confirm"
            )
            submitted = st.form_submit_button("Create account")

        if submitted:
            ok, msg = auth.signup(
                new_user, new_email, new_pw, confirm
            )
            (st.success if ok else st.error)(msg)


def get_data():
    try:
        return load_dataset()
    except Exception as e:
        st.error("Could not load the real Kaggle dataset.")
        st.write(str(e))
        st.info("Please check the dataset connection and try again.")
        st.stop()


def home_page():
    st.title("🏠 Fake Job Posting Detector")
    st.write(
        f"Welcome, **{st.session_state.user['username']}**!"
    )

    st.write(
        "This project uses a real job posting dataset "
        "to identify potentially fraudulent job advertisements."
    )

    df = get_data()

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Job Postings", len(df))
    c2.metric(
        "Fake Job Postings",
        int(df["fraudulent"].sum())
    )
    c3.metric(
        "Real Job Postings",
        int((df["fraudulent"] == 0).sum())
    )

    st.subheader("Dataset Information")
    st.write("Source: Kaggle - Real or Fake Job Posting Prediction")
    st.write(f"Total columns: {len(df.columns)}")

    st.subheader("Common Warning Signs")
    st.markdown(
        "- Requests for registration fees\n"
        "- Unrealistic salary promises\n"
        "- Missing company information\n"
        "- Suspicious job descriptions\n"
        "- Requests for sensitive personal information"
    )


def overview_page():
    st.title("📊 Real Dataset Overview")

    df = get_data()

    label = df["fraudulent"].map({
        0: "Real",
        1: "Fake"
    })

    left, right = st.columns(2)

    with left:
        st.subheader("Real vs Fake Jobs")
        st.bar_chart(label.value_counts())

    with right:
        st.subheader("Fake Jobs by Employment Type")

        if "employment_type" in df.columns:
            fake_jobs = df[df["fraudulent"] == 1]
            st.bar_chart(
                fake_jobs["employment_type"].fillna("Unknown").value_counts()
            )

    st.subheader("Browse Real Dataset")

    choice = st.selectbox(
        "Filter Jobs",
        ["All", "Real only", "Fake only"]
    )

    if choice == "Real only":
        shown = df[df["fraudulent"] == 0]
    elif choice == "Fake only":
        shown = df[df["fraudulent"] == 1]
    else:
        shown = df

    st.dataframe(
        shown.head(500),
        use_container_width=True,
        hide_index=True
    )

    st.caption("Showing up to 500 rows for easier browsing.")


def prediction_page():
    st.title("🔍 Fake Job Prediction")

    st.write("Enter a job posting to analyze it.")

    with st.form("predict_form"):
        title = st.text_input("Job Title")
        description = st.text_area("Job Description")
        company = st.text_area("Company Profile")

        submitted = st.form_submit_button("Analyze Job")

    if submitted:
        if not title.strip() or len(description.strip()) < 20:
            st.error("Enter a title and description of at least 20 characters.")
            return

        with st.spinner("Training model on real dataset..."):
            model, accuracy, _, _ = train_model()

        text = (
            title + " " + company + " " + description
        )

        probability = model.predict_proba([text])[0][1]

        st.metric("Model Test Accuracy", f"{accuracy:.2%}")

        st.progress(
            float(probability),
            text=f"Fake Probability: {probability:.1%}"
        )

        if probability >= 0.5:
            st.error("⚠️ This job posting appears suspicious.")
        else:
            st.success("This job posting appears legitimate.")

        st.caption(
            "Machine learning predictions are estimates, "
            "not guarantees. Always verify employers independently."
        )


def main():
    if "user" not in st.session_state:
        auth_page()
        return

    pages = {
        "🏠 Home": home_page,
        "📊 Data Overview": overview_page,
        "🔍 Prediction": prediction_page
    }

    with st.sidebar:
        st.write(
            f"Logged in as **{st.session_state.user['username']}**"
        )

        page = st.radio("Navigation", list(pages))

        if st.button("Log out"):
            st.session_state.clear()
            st.rerun()

    pages[page]()


main()
