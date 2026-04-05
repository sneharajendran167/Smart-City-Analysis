import pandas as pd 
import streamlit as st
import pickle
import re
import string
import plotly.express as px
from wordcloud import WordCloud
import seaborn as sns
import matplotlib.pyplot as plt 

# Load best model
model = pickle.load(open("sentiment_model1.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer1.pkl", "rb"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\x00-\x7F]+', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.set_page_config(
    page_title="Citizen Complaint Sentiment Analysis",
    layout="wide",
    page_icon="💬"
)


st.title("📊 Sentiment Analysis")

user_input = st.text_area("Enter your complaint here:")

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Enter text")
    else:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])

        prediction = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0] 

        # IMPROVED DECISION
        max_prob = max(proba)

        if max_prob < 0.6:
            final_pred = "neutral"
        else:
            final_pred = prediction

        # DISPLAY RESULT
        if final_pred == "positive":
            st.success("😊 Positive Sentiment")
        elif final_pred == "negative":
            st.error("😡 Negative Sentiment")
        else:
            st.info("😐 Neutral Sentiment") 