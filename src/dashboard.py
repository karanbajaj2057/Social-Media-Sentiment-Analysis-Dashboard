import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import os
import re

# --- 1. SETTINGS & ASSETS ---
st.set_page_config(page_title="Sentiment Dashboard", layout="wide")

# Paths to models (adjusting for folder structure)
MODEL_PATH = "models/sentiment_model.pkl"
VECTORIZER_PATH = "models/vectorizer.pkl"
DATA_PATH = "data/social_media_data.csv"

# Function to clean user input (must match training logic)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# Load models safely
@st.cache_resource
def load_artifacts():
    if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
        return model, vectorizer
    return None, None

model, vectorizer = load_artifacts()

# --- 2. SIDEBAR ---
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox("Choose Mode", ["Single Prediction", "Bulk Analytics"])

# --- 3. MAIN INTERFACE ---
st.title("📊 Social Media Sentiment Analysis Dashboard")
st.markdown("Analyze brand reputation and customer emotions in real-time.")

if model is None:
    st.error("Model files not found! Please run the training notebook/script first.")
else:
    if app_mode == "Single Prediction":
        st.subheader("🔍 Analyze a Single Comment")
        user_input = st.text_area("Enter a tweet or comment here:", placeholder="e.g., I love the new interface!")
        
        if st.button("Predict Sentiment"):
            if user_input.strip() != "":
                cleaned = clean_text(user_input)
                vec = vectorizer.transform([cleaned])
                prediction = model.predict(vec)[0]
                
                # Dynamic UI feedback
                if prediction == "positive":
                    st.success(f"Sentiment: **{prediction.upper()}** 😊")
                elif prediction == "negative":
                    st.error(f"Sentiment: **{prediction.upper()}** 😡")
                else:
                    st.info(f"Sentiment: **{prediction.upper()}** 😐")
            else:
                st.warning("Please enter some text.")

    elif app_mode == "Bulk Analytics":
        st.subheader("📈 Historical Data Visualization")
        if os.path.exists(DATA_PATH):
            df = pd.read_csv(DATA_PATH)
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Pie Chart
                fig_pie = px.pie(df, names='sentiment', title='Overall Sentiment Breakdown',
                                 color_discrete_sequence=px.colors.qualitative.Set3)
                st.plotly_chart(fig_pie, use_container_width=True)
                
            with col2:
                # Bar Chart
                sentiment_counts = df['sentiment'].value_counts().reset_index()
                fig_bar = px.bar(sentiment_counts, x='sentiment', y='count', 
                                 title='Comment Volume by Sentiment',
                                 color='sentiment')
                st.plotly_chart(fig_bar, use_container_width=True)

            st.write("### Raw Data Preview")
            st.dataframe(df.head(10))
        else:
            st.error("Data file not found in data/ folder.")