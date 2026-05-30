import os
import sys
import re
import joblib
import numpy as np

# Add parent directory to path to handle package imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import clean_text

class TicketPredictor:
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.vectorizer = None
        self.category_model = None
        self.priority_model = None
        self.is_loaded = False
        
    def load_models(self):
        """Loads vectorizer and classifiers from disk if not already loaded."""
        if self.is_loaded:
            return
            
        vectorizer_path = os.path.join(self.models_dir, "tfidf_vectorizer.pkl")
        category_path = os.path.join(self.models_dir, "category_model.pkl")
        priority_path = os.path.join(self.models_dir, "priority_model.pkl")
        
        # Check if model files exist
        if not (os.path.exists(vectorizer_path) and os.path.exists(category_path) and os.path.exists(priority_path)):
            raise FileNotFoundError("Model files are missing. Please run model training first.")
            
        self.vectorizer = joblib.load(vectorizer_path)
        self.category_model = joblib.load(category_path)
        self.priority_model = joblib.load(priority_path)
        self.is_loaded = True
        print("Models loaded successfully.")
        
    def detect_spam_or_gibberish(self, text):
        """Simple checks to flag empty, too short, or meaningless tickets."""
        if not text or not isinstance(text, str):
            return True, "Ticket is empty or invalid."
            
        stripped = text.strip()
        if len(stripped) < 15:
            return True, "Ticket text is too short to be processed (minimum 15 characters)."
            
        words = stripped.split()
        if len(words) < 3:
            return True, "Ticket must contain at least 3 words."
            
        # Check if there is at least some alphabetic characters
        letters = re.sub(r'[^a-zA-Z]', '', stripped)
        if len(letters) / len(stripped) < 0.3:
            return True, "Ticket contains too many special characters or numbers and lacks readable text."
            
        return False, ""

    def predict(self, ticket_text):
        """
        Takes raw ticket text and returns a dictionary with predictions,
        confidence scores, auto-escalation flags, and clean text.
        """
        # 1. Load models if not loaded
        self.load_models()
        
        # 2. Check for spam/gibberish
        is_spam, spam_reason = self.detect_spam_or_gibberish(ticket_text)
        if is_spam:
            return {
                "success": False,
                "error": spam_reason,
                "is_spam": True
            }
            
        # 3. Preprocess text
        cleaned = clean_text(ticket_text)
        if not cleaned:
            return {
                "success": False,
                "error": "NLP Preprocessing resulted in an empty string (all words removed). Please provide more descriptive text.",
                "is_spam": False
            }
            
        # 4. Vectorize text
        vector = self.vectorizer.transform([cleaned])
        
        # 5. Predict Category & Confidence
        cat_pred = self.category_model.predict(vector)[0]
        cat_probs = self.category_model.predict_proba(vector)[0]
        cat_idx = list(self.category_model.classes_).index(cat_pred)
        cat_conf = float(cat_probs[cat_idx])
        
        # 6. Predict Priority & Confidence
        prio_pred = self.priority_model.predict(vector)[0]
        prio_probs = self.priority_model.predict_proba(vector)[0]
        prio_idx = list(self.priority_model.classes_).index(prio_pred)
        prio_conf = float(prio_probs[prio_idx])
        
        # 7. Check for Auto-Escalation
        # High priority or specific critical keyword trigger
        escalate = False
        escalate_reason = []
        
        if prio_pred == "High":
            escalate = True
            escalate_reason.append("AI predicted High Priority.")
            
        critical_keywords = [
            "hacked", "security leak", "leak", "unauthorized charge", "double charged", 
            "fraud", "exploit", "compromised", "breach", "server down", "emergency", 
            "service outage", "crash", "stolen", "unauthorized transaction", "chargeback"
        ]
        
        lower_text = ticket_text.lower()
        matched_words = [word for word in critical_keywords if word in lower_text]
        if matched_words:
            escalate = True
            escalate_reason.append(f"Contains critical security/financial terms: {', '.join(matched_words)}.")
            
        return {
            "success": True,
            "cleaned_text": cleaned,
            "category": cat_pred,
            "category_confidence": cat_conf,
            "category_probabilities": dict(zip(self.category_model.classes_, cat_probs.tolist())),
            "priority": prio_pred,
            "priority_confidence": prio_conf,
            "priority_probabilities": dict(zip(self.priority_model.classes_, prio_probs.tolist())),
            "auto_escalate": escalate,
            "escalation_reason": " & ".join(escalate_reason) if escalate else "",
            "is_spam": False
        }

# For simple testing
if __name__ == "__main__":
    predictor = TicketPredictor()
    # Test text
    test_text = "I saw an unauthorized charge of $150 on my credit card last Monday. Please help immediately!"
    try:
        results = predictor.predict(test_text)
        print("Test Predictions:")
        print(results)
    except Exception as e:
        print(f"Error (models may not be trained yet): {e}")
