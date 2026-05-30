import os
import json

def create_notebook():
    os.makedirs("notebooks", exist_ok=True)
    
    # Cells list
    cells = []
    
    # Cell 1: Markdown Title
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# AI-Powered Customer Support Ticket Classification & Priority Prediction System\n",
            "### Natural Language Processing & Machine Learning Pipeline\n",
            "\n",
            "This notebook walks through the step-by-step development of our Machine Learning models for:\n",
            "1. **Category Classification** (6 Categories: Technical Issue, Payment Problem, Delivery Issue, Account Access, Refund Request, General Inquiry)\n",
            "2. **Priority Prediction** (3 Priorities: High, Medium, Low)\n",
            "\n",
            "#### Pipeline Steps:\n",
            "- Data Loading & Exploratory Data Analysis (EDA)\n",
            "- Advanced NLP Preprocessing (Tokenization, Stopword Removal, Lemmatization)\n",
            "- Feature Extraction using TF-IDF Vectorization\n",
            "- Model Training and Performance Comparison (Logistic Regression, Multinomial Naive Bayes, Random Forest)\n",
            "- Model Evaluation (Accuracy, Precision, Recall, F1-Score, Confusion Matrix)\n",
            "- Serializing the best model files using `joblib` for deployment"
        ]
    })
    
    # Cell 2: Code Imports
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import joblib\n",
            "\n",
            "# Add parent directory to path to enable importing local modules\n",
            "sys.path.append(os.path.abspath(\"..\"))\n",
            "from app.utils import clean_text\n",
            "\n",
            "print(\"Libraries and custom preprocessing modules imported successfully!\")"
        ]
    })
    
    # Cell 3: Markdown EDA
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Load Dataset & Exploratory Data Analysis (EDA)\n",
            "\n",
            "We will load the synthesized dataset of customer support tickets and analyze class distributions and ticket text characteristics."
        ]
    })
    
    # Cell 4: Code Load Data
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df = pd.read_csv(\"../dataset/tickets_dataset.csv\")\n",
            "print(f\"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.\\n\")\n",
            "print(\"First 5 tickets:\")\n",
            "df.head()"
        ]
    })
    
    # Cell 5: Code EDA Charts
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "fig, axes = plt.subplots(1, 2, figsize=(16, 6))\n",
            "\n",
            "# Category Distribution\n",
            "sns.countplot(data=df, y='category', order=df['category'].value_counts().index, ax=axes[0], palette='viridis')\n",
            "axes[0].set_title('Distribution of Ticket Categories')\n",
            "axes[0].set_xlabel('Count')\n",
            "\n",
            "# Priority Distribution\n",
            "sns.countplot(data=df, x='priority', order=['Low', 'Medium', 'High'], ax=axes[1], palette='plasma')\n",
            "axes[1].set_title('Distribution of Ticket Priorities')\n",
            "axes[1].set_ylabel('Count')\n",
            "\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    })

    # Cell 6: Code Text Length Analysis
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "df['word_count'] = df['ticket_text'].apply(lambda x: len(x.split()))\n",
            "df['char_count'] = df['ticket_text'].apply(len)\n",
            "\n",
            "print(\"Basic Text Length Statistics:\")\n",
            "print(df[['word_count', 'char_count']].describe())\n",
            "\n",
            "plt.figure(figsize=(10, 5))\n",
            "sns.histplot(data=df, x='word_count', hue='category', multiple='stack', bins=30, palette='Set2')\n",
            "plt.title('Word Count Distribution by Ticket Category')\n",
            "plt.xlabel('Word Count')\n",
            "plt.show()"
        ]
    })

    # Cell 7: Markdown Preprocessing
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Text Preprocessing\n",
            "\n",
            "We will apply the custom preprocessing module `clean_text` from `app/utils.py`. This covers:\n",
            "1. Lowercase conversion\n",
            "2. HTML and URL removal\n",
            "3. Punctuation removal\n",
            "4. Digit removal\n",
            "5. Tokenization\n",
            "6. Stopword removal\n",
            "7. Lemmatization using WordNet Lemmatizer"
        ]
    })

    # Cell 8: Code Clean Text
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(\"Original ticket:\")\n",
            "original = df['ticket_text'].iloc[0]\n",
            "print(original)\n",
            "print(\"\\nCleaned ticket:\")\n",
            "print(clean_text(original))\n",
            "\n",
            "print(\"\\nCleaning the entire dataset (this may take a few seconds)...\")\n",
            "df['cleaned_text'] = df['ticket_text'].apply(clean_text)\n",
            "print(\"Text cleaning complete!\")"
        ]
    })

    # Cell 9: Markdown Vectorization
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. TF-IDF Vectorization & Split\n",
            "\n",
            "Convert clean text sentences to numerical vectors representing TF-IDF values of unigrams and bigrams."
        ]
    })

    # Cell 10: Code Split & Fit
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.feature_extraction.text import TfidfVectorizer\n",
            "\n",
            "# Features and Targets\n",
            "X = df['cleaned_text']\n",
            "y_cat = df['category']\n",
            "y_prio = df['priority']\n",
            "\n",
            "# Split for Category classification (stratified)\n",
            "X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(\n",
            "    X, y_cat, test_size=0.2, random_state=42, stratify=y_cat\n",
            ")\n",
            "\n",
            "# Split for Priority classification (stratified)\n",
            "X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(\n",
            "    X, y_prio, test_size=0.2, random_state=42, stratify=y_prio\n",
            ")\n",
            "\n",
            "# Build Vectorizer on the category training set (covers all texts)\n",
            "vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, min_df=2)\n",
            "X_train_c_vec = vectorizer.fit_transform(X_train_c)\n",
            "X_test_c_vec = vectorizer.transform(X_test_c)\n",
            "\n",
            "X_train_p_vec = vectorizer.transform(X_train_p)\n",
            "X_test_p_vec = vectorizer.transform(X_test_p)\n",
            "\n",
            "print(f\"TF-IDF Vocabulary size: {len(vectorizer.vocabulary_)} terms.\")\n",
            "print(f\"Train feature matrix shape: {X_train_c_vec.shape}\")"
        ]
    })

    # Cell 11: Markdown Category Model
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Train Category Classification Models\n",
            "\n",
            "We compare three algorithms:\n",
            "1. **Logistic Regression**\n",
            "2. **Multinomial Naive Bayes**\n",
            "3. **Random Forest**"
        ]
    })

    # Cell 12: Code Train Category
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.naive_bayes import MultinomialNB\n",
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay\n",
            "\n",
            "models = {\n",
            "    \"Logistic Regression\": LogisticRegression(max_iter=1000, random_state=42),\n",
            "    \"Naive Bayes\": MultinomialNB(),\n",
            "    \"Random Forest\": RandomForestClassifier(n_estimators=150, random_state=42)\n",
            "}\n",
            "\n",
            "cat_accuracies = {}\n",
            "best_cat_model = None\n",
            "best_cat_acc = 0\n",
            "best_cat_name = \"\"\n",
            "\n",
            "for name, model in models.items():\n",
            "    model.fit(X_train_c_vec, y_train_c)\n",
            "    preds = model.predict(X_test_c_vec)\n",
            "    acc = accuracy_score(y_test_c, preds)\n",
            "    cat_accuracies[name] = acc\n",
            "    print(f\"=== {name} Category Classification ===\")\n",
            "    print(f\"Accuracy: {acc:.4f}\")\n",
            "    print(classification_report(y_test_c, preds))\n",
            "    print(\"\\n\")\n",
            "    \n",
            "    if acc > best_cat_acc:\n",
            "        best_cat_acc = acc\n",
            "        best_cat_model = model\n",
            "        best_cat_name = name"
        ]
    })

    # Cell 13: Code CM Category
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(f\"Plotting Confusion Matrix for the best Category model: {best_cat_name}\")\n",
            "fig, ax = plt.subplots(figsize=(8, 8))\n",
            "ConfusionMatrixDisplay.from_estimator(best_cat_model, X_test_c_vec, y_test_c, cmap='Blues', ax=ax, xticks_rotation=45)\n",
            "plt.title(f'Category Confusion Matrix - {best_cat_name}')\n",
            "plt.show()"
        ]
    })

    # Cell 14: Markdown Priority Model
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Train Priority Prediction Models\n",
            "\n",
            "We compare the same three algorithms for priority classification (High, Medium, Low)."
        ]
    })

    # Cell 15: Code Train Priority
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "prio_accuracies = {}\n",
            "best_prio_model = None\n",
            "best_prio_acc = 0\n",
            "best_prio_name = \"\"\n",
            "\n",
            "for name, model in models.items():\n",
            "    model.fit(X_train_p_vec, y_train_p)\n",
            "    preds = model.predict(X_test_p_vec)\n",
            "    acc = accuracy_score(y_test_p, preds)\n",
            "    prio_accuracies[name] = acc\n",
            "    print(f\"=== {name} Priority Prediction ===\")\n",
            "    print(f\"Accuracy: {acc:.4f}\")\n",
            "    print(classification_report(y_test_p, preds))\n",
            "    print(\"\\n\")\n",
            "    \n",
            "    if acc > best_prio_acc:\n",
            "        best_prio_acc = acc\n",
            "        best_prio_model = model\n",
            "        best_prio_name = name"
        ]
    })

    # Cell 16: Code CM Priority
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(f\"Plotting Confusion Matrix for the best Priority model: {best_prio_name}\")\n",
            "fig, ax = plt.subplots(figsize=(6, 6))\n",
            "ConfusionMatrixDisplay.from_estimator(best_prio_model, X_test_p_vec, y_test_p, cmap='Oranges', ax=ax)\n",
            "plt.title(f'Priority Confusion Matrix - {best_prio_name}')\n",
            "plt.show()"
        ]
    })

    # Cell 17: Markdown Save
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Model Serialization & Verification\n",
            "\n",
            "Save the best trained classifiers and the TF-IDF vectorizer to the `models/` directory for production inference."
        ]
    })

    # Cell 18: Code Save Files
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "os.makedirs(\"../models\", exist_ok=True)\n",
            "\n",
            "# Save the vectorizer\n",
            "joblib.dump(vectorizer, \"../models/tfidf_vectorizer.pkl\")\n",
            "print(\"Saved TF-IDF vectorizer.\")\n",
            "\n",
            "# Save the best Category model\n",
            "joblib.dump(best_cat_model, \"../models/category_model.pkl\")\n",
            "print(f\"Saved Category Classifier ({best_cat_name}).\")\n",
            "\n",
            "# Save the best Priority model\n",
            "joblib.dump(best_prio_model, \"../models/priority_model.pkl\")\n",
            "print(f\"Saved Priority Classifier ({best_prio_name}).\")\n",
            "\n",
            "print(\"\\nSerialization complete!\")"
        ]
    })

    # Cell 19: Markdown Inference
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "### Real-Time Inference Test\n",
            "\n",
            "Let's test loading our models and performing a prediction on a sample support ticket."
        ]
    })

    # Cell 20: Code Inference Test
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load objects\n",
            "v = joblib.load(\"../models/tfidf_vectorizer.pkl\")\n",
            "c_m = joblib.load(\"../models/category_model.pkl\")\n",
            "p_m = joblib.load(\"../models/priority_model.pkl\")\n",
            "\n",
            "test_ticket = \"My server is throwing a 500 error when users log in. We are losing transactions!\"\n",
            "print(f\"Test ticket: {test_ticket}\")\n",
            "\n",
            "# Clean & vectorize\n",
            "clean_test = clean_text(test_ticket)\n",
            "test_vec = v.transform([clean_test])\n",
            "\n",
            "# Predict\n",
            "pred_cat = c_m.predict(test_vec)[0]\n",
            "pred_prio = p_m.predict(test_vec)[0]\n",
            "cat_prob = np.max(c_m.predict_proba(test_vec)[0])\n",
            "prio_prob = np.max(p_m.predict_proba(test_vec)[0])\n",
            "\n",
            "print(f\"\\nPredicted Category: {pred_cat} (Confidence: {cat_prob:.2f})\")\n",
            "print(f\"Predicted Priority: {pred_prio} (Confidence: {prio_prob:.2f})\")"
        ]
    })
    
    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open("notebooks/model_training.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=1)
        
    print("Jupyter notebook model_training.ipynb successfully created!")

if __name__ == "__main__":
    create_notebook()
