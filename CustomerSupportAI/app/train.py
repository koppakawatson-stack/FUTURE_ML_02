import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Add app directory to path to enable running from project root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import clean_text

def train_pipeline():
    print("Starting Model Training Pipeline...")
    
    # Dynamically resolve project root (parent directory of app)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(project_root, "dataset", "tickets_dataset.csv")
    models_dir = os.path.join(project_root, "models")
    
    # 1. Load dataset
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found at {dataset_path}. Run generate_dataset.py first.")
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset with {len(df)} records.")
    
    # 2. Preprocess text
    print("Preprocessing ticket text (cleaning, stopword removal, lemmatization)...")
    df['cleaned_text'] = df['ticket_text'].apply(clean_text)
    
    # Check for empty strings after preprocessing (just in case)
    df = df[df['cleaned_text'].str.strip() != ""].reset_index(drop=True)
    print(f"Dataset size after cleaning: {len(df)}")
    
    # 3. Features & Targets
    X = df['cleaned_text']
    y_cat = df['category']
    y_prio = df['priority']
    
    # 4. Train/Test Split (80/20)
    X_train, X_test, y_cat_train, y_cat_test, y_prio_train, y_prio_test = train_test_split(
        X, y_cat, y_prio, test_size=0.2, random_state=42, stratify=y_cat
    )
    
    # 5. TF-IDF Vectorization
    print("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Create models directory
    os.makedirs(models_dir, exist_ok=True)
    
    # Save the vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Saved TF-IDF Vectorizer to {vectorizer_path}")
    
    # Define models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42)
    }
    
    results = {}
    best_cat_model = None
    best_cat_score = 0
    best_cat_name = ""
    
    print("\n" + "="*50)
    print("EVALUATING CATEGORY CLASSIFICATION MODELS")
    print("="*50)
    
    for name, model in models.items():
        print(f"\nTraining {name} for Category Classification...")
        model.fit(X_train_vec, y_cat_train)
        preds = model.predict(X_test_vec)
        
        acc = accuracy_score(y_cat_test, preds)
        print(f"{name} Accuracy: {acc:.4f}")
        print(classification_report(y_cat_test, preds))
        
        # Save evaluation metrics
        results[f"cat_{name}"] = {
            "accuracy": acc,
            "report": classification_report(y_cat_test, preds, output_dict=True),
            "cm": confusion_matrix(y_cat_test, preds).tolist()
        }
        
        if acc > best_cat_score:
            best_cat_score = acc
            best_cat_model = model
            best_cat_name = name
            
    print(f"\n--> Best Category Model: {best_cat_name} with Accuracy {best_cat_score:.4f}")
    cat_model_path = os.path.join(models_dir, "category_model.pkl")
    joblib.dump(best_cat_model, cat_model_path)
    print(f"Saved Category Model to {cat_model_path}")
    
    best_prio_model = None
    best_prio_score = 0
    best_prio_name = ""
    
    print("\n" + "="*50)
    print("EVALUATING PRIORITY CLASSIFICATION MODELS")
    print("="*50)
    
    # Retrain/Test Split for Priority stratified split
    X_train_p, X_test_p, y_prio_train_p, y_prio_test_p = train_test_split(
        X, y_prio, test_size=0.2, random_state=42, stratify=y_prio
    )
    X_train_vec_p = vectorizer.transform(X_train_p)
    X_test_vec_p = vectorizer.transform(X_test_p)
    
    for name, model in models.items():
        print(f"\nTraining {name} for Priority Prediction...")
        model.fit(X_train_vec_p, y_prio_train_p)
        preds = model.predict(X_test_vec_p)
        
        acc = accuracy_score(y_prio_test_p, preds)
        print(f"{name} Accuracy: {acc:.4f}")
        print(classification_report(y_prio_test_p, preds))
        
        results[f"prio_{name}"] = {
            "accuracy": acc,
            "report": classification_report(y_prio_test_p, preds, output_dict=True),
            "cm": confusion_matrix(y_prio_test_p, preds).tolist()
        }
        
        if acc > best_prio_score:
            best_prio_score = acc
            best_prio_model = model
            best_prio_name = name
            
    print(f"\n--> Best Priority Model: {best_prio_name} with Accuracy {best_prio_score:.4f}")
    prio_model_path = os.path.join(models_dir, "priority_model.pkl")
    joblib.dump(best_prio_model, prio_model_path)
    print(f"Saved Priority Model to {prio_model_path}")
    
    # Save training metrics comparison for visualization on UI
    comparison_results_path = os.path.join(models_dir, "model_comparison_results.pkl")
    joblib.dump(results, comparison_results_path)
    print(f"Saved model comparison metrics to {comparison_results_path}")
    print("\nTraining completed successfully!")

if __name__ == "__main__":
    train_pipeline()
