import re

def clean_social_media_text(text):
    """
    Cleans raw social media text by removing special characters, 
    links, and converting to lowercase.
    """
    # Convert to string and lowercase
    text = str(text).lower()
    
    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Remove extra whitespace
    text = text.strip()
    
    return text