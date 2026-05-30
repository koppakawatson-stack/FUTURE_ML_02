import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def download_nltk_resources():
    """Download required NLTK resources if not already present."""
    resources = {
        'stopwords': 'corpora/stopwords',
        'wordnet': 'corpora/wordnet',
        'punkt': 'tokenizers/punkt',
        'punkt_tab': 'tokenizers/punkt_tab',
        'omw-1.4': 'corpora/omw-1.4'
    }
    for res_name, res_path in resources.items():
        try:
            nltk.data.find(res_path)
        except LookupError:
            print(f"Downloading NLTK resource: {res_name}...")
            nltk.download(res_name, quiet=True)

# Run resource download on module import
download_nltk_resources()

# Initialize NLTK components
STOP_WORDS = set(stopwords.words('english'))
LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """
    Applies standard NLP preprocessing pipeline:
    1. Lowercase conversion
    2. Punctuation & Special Character removal
    3. Digits removal
    4. Tokenization
    5. Stopword removal
    6. Lemmatization
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase conversion
    text = text.lower()
    
    # Remove HTML tags if any
    text = re.sub(r'<[^>]+>', '', text)
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove digits
    text = re.sub(r'\d+', '', text)
    
    # Tokenization
    tokens = word_tokenize(text)
    
    # Stopword removal and Lemmatization
    cleaned_tokens = [
        LEMMATIZER.lemmatize(word)
        for word in tokens
        if word not in STOP_WORDS and len(word) > 1
    ]
    
    return " ".join(cleaned_tokens)
