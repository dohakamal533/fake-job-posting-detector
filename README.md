Fake Job Posting Detector

Project Description

Fake Job Posting Detector is a Python-based Machine Learning project that identifies potentially fraudulent job advertisements using Natural Language Processing (NLP).

Dataset

This project uses the real Real or Fake Fake Job Posting Prediction dataset from Kaggle.

- Dataset Source: "Kaggle - Fake Job Posting Dataset" (https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- Total Records: 17,880
- Total Features: 18
- Target Column: "fraudulent"
- 0 = Real Job
- 1 = Fake Job

The CSV is hosted separately on Hugging Face to avoid GitHub's file upload size limit.

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Natural Language Processing (NLP)

Project Features

- User Login and Signup
- Real Dataset Analysis
- Real vs Fake Job Statistics
- Machine Learning Classification
- Job Posting Prediction
- Interactive Dashboard

Machine Learning

The project uses:

- TF-IDF Vectorization
- Logistic Regression
- Train-Test Split

How to Run

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run app.py

Developer

Doha Kamal

Project Purpose

This project demonstrates how Machine Learning can help identify suspicious job advertisements using real-world data.
# 🕵️‍♂️ Fake Job Posting Detector

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-NLP-orange.svg)
![Status](https://img.shields.io/badge/Status-Active-success.svg)

A Machine Learning web application designed to identify fraudulent job postings using Natural Language Processing (NLP) and text classification. This tool helps job seekers stay safe from scams by analyzing job descriptions and flagging suspicious patterns.

## 🚀 Key Features
*   **Real-time Detection:** Instantly classifies job postings as legitimate or fraudulent.
*   **NLP-Powered Analysis:** Utilizes advanced text processing to detect scam indicators.
*   **User-Friendly Interface:** Clean, intuitive dashboard for quick and easy checks.
*   **High Accuracy:** Trained on a diverse dataset to ensure reliable predictions.

## 🛠️ Tech Stack
*   **Language:** Python
*   **Machine Learning:** Scikit-Learn, Pandas, NumPy
*   **NLP:** NLTK / SpaCy
*   **Framework:** Streamlit / Flask

## 💻 Local Setup Instructions
1. Clone the repository:
   git clone https://github.com/dohakamal533/fake-job-posting-detector.git

2. Navigate to the project directory:
   cd fake-job-posting-detector

3. Install required dependencies:
   pip install -r requirements.txt

4. Run the application:
   streamlit run app.py
