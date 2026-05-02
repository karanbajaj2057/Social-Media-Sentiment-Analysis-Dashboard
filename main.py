import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Import modular logic from your src folder
from src.text_utils import clean_social_media_text
from src.data_simulator import generate_synthetic_data

def run_pipeline():
    print("--- Starting Sentiment Analysis Pipeline ---")

    # 1. SETUP PATHS
    DATA_PATH = "data/social_media_data.csv"
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "sentiment_model.pkl")
    VECTORIZER_PATH = os.path.join(MODEL_DIR, "vectorizer.pkl")

    # Ensure directories exist
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 2. DATA ACQUISITION
    if not os.path.exists(DATA_PATH):
        print("Data not found. Generating synthetic dataset...")
        generate_synthetic_data(DATA_PATH)
    
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows of data.")

    # 3. PREPROCESSING
    print("Cleaning text data...")
    # Using the modular function from src/text_utils.py
    df['cleaned_text'] = df['text'].apply(clean_social_media_text)

    # 4. FEATURE EXTRACTION
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=1500, stop_words='english')
    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['sentiment']

    # 5. MODEL TRAINING
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Logistic Regression model...")
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # 6. EVALUATION
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Training Complete!")
    print(f"Accuracy Score: {acc:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # 7. SAVING ARTIFACTS
    print(f"Saving model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    
    print("\n--- Pipeline Finished Successfully ---")
    print("You can now run: streamlit run app/dashboard.py")

if __name__ == "__main__":
    try:
        run_pipeline()
    except Exception as e:
        print(f"❌ An error occurred: {e}")