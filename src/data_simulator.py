import pandas as pd
import os

def generate_synthetic_data(file_path="data/social_media_data.csv"):
    """Creates a synthetic dataset for sentiment analysis."""
    data = {
        "text": [
            "I love this new update! So smooth.", 
            "Terrible service, I want a refund.",
            "It's okay, nothing special.", 
            "Best experience ever!",
            "The app keeps crashing.", 
            "Average product for the price.",
            "Highly recommended to everyone!", 
            "I hate the new UI.",
            "Not bad, could be better.", 
            "Absolutely amazing work!"
        ] * 10,
        "sentiment": ["positive", "negative", "neutral", "positive", "negative", "neutral", "positive", "negative", "neutral", "positive"] * 10
    }
    
    df = pd.DataFrame(data)
    
    # Ensure data directory exists
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    df.to_csv(file_path, index=False)
    print(f"✅ Success: Synthetic dataset created at {file_path}")

if __name__ == "__main__":
    generate_synthetic_data()