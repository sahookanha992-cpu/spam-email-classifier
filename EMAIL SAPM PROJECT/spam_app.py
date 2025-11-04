# 🎯 Enhanced Spam Email Classifier App
# Author: Brahmananda Sahoo | Internship Project 2025

import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

# 🧱 Must be first Streamlit command
st.set_page_config(page_title="Spam Email Classifier", page_icon="📧", layout="centered")

# -----------------------------
# ⚙️ Train Model Function
# -----------------------------
@st.cache_resource
def train_model():
    data = pd.read_csv("spam.csv", encoding='latin-1')
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
    data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        data['message'], data['label_num'], test_size=0.2, random_state=42
    )

    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test_tfidf))

    return model, vectorizer, accuracy

# Load model
model, vectorizer, accuracy = train_model()

# -----------------------------
# 🎨 Page Design
# -----------------------------
st.markdown(
    """
    <style>
        body {
            background-color: #f8f9fa;
        }
        .main-title {
            font-size: 40px;
            color: #0077b6;
            text-align: center;
            font-weight: bold;
        }
        .footer {
            text-align: center;
            color: gray;
            font-size: 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='main-title'>📧 Spam Email Classifier</div>", unsafe_allow_html=True)
st.write("Detect whether a message is **Spam** or **Not Spam (Ham)** using Machine Learning.")

# -----------------------------
# 📊 Sidebar Information
# -----------------------------
st.sidebar.header("ℹ️ About Project")
st.sidebar.write("""
This app uses **Naive Bayes** and **TF-IDF** to detect spam messages.

**Features:**
- Classify custom text
- Upload a text file
- See prediction confidence
- View model accuracy
""")

st.sidebar.success(f"🎯 Model Accuracy: {accuracy*100:.2f}%")

# -----------------------------
# 🧩 User Input Section
# -----------------------------
st.subheader("✉️ Enter Message or Upload File")

user_input = st.text_area("Type or paste your email / message below:", height=150)

uploaded_file = st.file_uploader("Or upload a text file (.txt)", type=["txt"])
if uploaded_file is not None:
    file_content = uploaded_file.read().decode("utf-8")
    user_input = file_content

# -----------------------------
# 🚀 Prediction Logic
# -----------------------------
if st.button("🔍 Classify Message"):
    if user_input.strip() == "":
        st.warning("Please enter or upload a message before classifying.")
    else:
        text_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(text_tfidf)[0]
        prob = model.predict_proba(text_tfidf)[0]

        if prediction == 1:
            st.error(f"🚨 This message is **SPAM**! (Confidence: {prob[1]*100:.2f}%)")
        else:
            st.success(f"✅ This message is **NOT SPAM (HAM)**. (Confidence: {prob[0]*100:.2f}%)")

# -----------------------------
# 🧾 Footer
# -----------------------------
st.markdown("---")
st.markdown(
    "<div class='footer'>Built with ❤️ by <b>Brahmananda Sahoo</b> | Internship Project 2025</div>",
    unsafe_allow_html=True,
)
