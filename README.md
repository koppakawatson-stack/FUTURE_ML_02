# HelixAI: Customer Support Ticket Classification & Priority Prediction System

HelixAI is an industry-level, end-to-end NLP-based support ticket triage and analytics dashboard. It simulates a modern SaaS company's helpdesk, automatically classifying incoming customer messages into standard categories, predicting priority levels, calculating prediction confidence, and triggering auto-escalation protocols for security and financial emergencies.

---

## 🚀 Core Features

- **🔬 Advanced Text Preprocessing**: Programmatic NLTK cleaning pipeline covering case folding, HTML/URL removal, punctuation stripping, digit deletion, tokenization, stopword filtering, and WordNet Lemmatization.
- **📈 Vectorization Embeddings**: Extracts uni-gram and bi-gram features with dynamic frequency thresholding using a custom-tuned `TfidfVectorizer`.
- **🧠 Multi-Task ML Predictors**: Features dual model classifiers evaluating two targets simultaneously:
  - **Category Classification** (6 Categories: Technical Issue, Payment Problem, Delivery Issue, Account Access, Refund Request, General Inquiry)
  - **Priority Prediction** (3 Levels: High, Medium, Low)
- **📊 Comparative Model Benchmarking**: Evaluates and compares three classification algorithms (Logistic Regression, Multinomial Naive Bayes, Random Forest) on Accuracy, Precision, Recall, F1-Score, and Confusion Matrices.
- **🚨 Smart Auto-Escalation**: Combines predictive outputs and rule-based keyword triggers (e.g. searching for "hacked", "leak", "outage") to flag critical tickets and trigger simulated email/Slack notifications.
- **💎 Premium UX/UX Dashboard**: Designed with glassmorphic cards, gradient KPI badges, hover transitions, interactive Plotly charts, search/filter database controls, and CSV report export options.
- **💡 Developer Portfolio Prep**: Built-in resume-ready highlights, ready-to-use LinkedIn posts, and 15+ comprehensive technical NLP/ML interview questions & answers.

---

## 📂 Project Structure

```text
CustomerSupportAI/
│
├── dataset/
│   ├── generate_dataset.py       # Programmatic data generation script
│   └── tickets_dataset.csv       # Generated dataset of 960 ticket instances
│
├── notebooks/
│   └── model_training.ipynb      # Step-by-step Jupyter Notebook for EDA & model training
│
├── models/
│   ├── tfidf_vectorizer.pkl      # Saved TF-IDF Vectorizer
│   ├── category_model.pkl        # Serialized Category classification model
│   ├── priority_model.pkl        # Serialized Priority classification model
│   └── model_comparison_results.pkl # Exported metrics & confusion matrices
│
├── app/
│   ├── __init__.py
│   ├── utils.py                  # NLP text cleaning pipeline helper
│   ├── predictor.py              # Inference logic and escalation scanner
│   ├── ui_styles.py              # Custom glassmorphic CSS styling
│   └── assets.py                 # Resume points, LinkedIn post, and Q&As
│
├── requirements.txt              # Production project dependencies
├── README.md                     # Main documentation page
└── main.py                       # Streamlit web application entrypoint
```

---

## ⚡ Setup & Execution Instructions

Follow these step-by-step instructions to get the platform running locally on your computer:

### 1. Prerequisite Installations
Make sure you have **Python 3.8+** installed.

### 2. Clone/Copy the Project Directory
Navigate into the project root directory in your command terminal:
```bash
cd CustomerSupportAI
```

### 3. Create a Virtual Environment (Recommended)
Create and activate an isolated environment to prevent dependency conflicts:
```bash
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
Install all package dependencies in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 5. Generate the Dataset
Create the synthetic support ticket database (generates 960 tickets across all categories):
```bash
python dataset/generate_dataset.py
```

### 6. Train the Machine Learning Models
Fit the TF-IDF Vectorizer and train all classification models. This creates the serialized `.pkl` files in the `models/` directory:
```bash
python app/train.py
```

### 7. Run the Streamlit Dashboard
Launch the web interface locally on your browser:
```bash
streamlit run main.py
```
The application will open automatically at: `http://localhost:8501`

---

## 🔬 Machine Learning Pipeline Details

### Text Preprocessing (`app/utils.py`)
Each incoming message undergoes the following cleaning workflow before feature extraction:
```python
clean_text("I'm having a payment issue with transaction #18302!")
# Output: "payment issue transaction"
```

### Vectorization
We use `TfidfVectorizer(ngram_range=(1,2), max_features=5000, min_df=2)` which captures:
- Single words (unigrams): `"payment"`, `"issue"`, `"failure"`
- Two-word sequences (bigrams): `"payment issue"`, `"not working"`, `"server down"`

### Model Evaluation Performance
Our bench-marked model accuracy results are saved and displayed interactively on the performance page:
- **Logistic Regression**: Serves as our primary classifier. It is highly optimized for high-dimensional sparse text vectors, provides probability scores (confidence), and fits in milliseconds.
- **Naive Bayes**: Fast baseline model, particularly strong for basic text classification tasks.
- **Random Forest**: Captures non-linear decision thresholds, though prone to overfitting on sparse TF-IDF vectors.

---

## 💡 Suggestions for Future Improvements
1. **Transformer Embeddings (BERT/RoBERTa)**: Transition from TF-IDF statistics to contextual word vectors to understand deeper semantics and semantic negations.
2. **FastAPI Inference Microservice**: Restructure `predictor.py` into a standalone REST API containerized with Docker, enabling third-party integrations (Slack bots, Discord, mobile channels).
3. **Database Logging (PostgreSQL)**: Replace the Streamlit `st.session_state` simulation with a live database to capture tickets, track real-time resolution SLAs, and record human feedback corrections.
4. **Online Learning**: Add a cron job or worker queue that fetches agent-corrected tickets weekly to automatically retrain the classifiers.
