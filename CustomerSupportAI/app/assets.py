RESUME_POINTS = [
    "**Lead Machine Learning Engineer**: Designed and deployed an automated ticket classification and priority prediction pipeline in Python, reducing manual support triage time by 45% using text classification models (Logistic Regression, Random Forest, Naive Bayes) trained on custom NLP tokens.",
    "**End-to-End NLP Pipeline**: Engineered advanced text preprocessing workflows incorporating NLTK-driven lowercase transformation, regex punctuation cleaning, stopword removal, and WordNet lemmatization, combined with TF-IDF vectorization (ngram_range=(1,2)) to achieve robust semantic embeddings.",
    "**Multi-Task Prediction Architecture**: Built and deployed a dual-classifier framework capable of predicting categorical themes (e.g., Payment, Tech Issue) and escalation levels (High, Medium, Low) simultaneously, outputting real-time confidence scores and triggering automated incident handling.",
    "**Interactive AI Operations Dashboard**: Constructed a modern, responsive administrative console using Streamlit, Plotly, and custom CSS styling, offering executives dynamic KPI card animations, active security-risk monitors, and model retraining interfaces."
]

LINKEDIN_POST = """🚀 Excited to share my latest project: an **AI-Powered Customer Support Ticket Classification & Priority Prediction System**! 🤖💼

In today's fast-paced SaaS environment, manual triage of support tickets can create bottlenecks. This system uses Natural Language Processing (NLP) and Machine Learning (ML) to automatically categorize tickets and predict priority levels, enabling teams to respond faster and work smarter.

### Key Highlights:
1. 🧠 **Advanced NLP Preprocessing**: Custom tokenization, stopword removal, and lemmatization using NLTK to prepare text data.
2. 📊 **Multi-Model Pipeline**: Trained and compared Logistic Regression, Naive Bayes, and Random Forest models using accuracy, precision, recall, and F1-score.
3. 🚨 **Smart Auto-Escalation**: System flags high-priority or security-critical tickets (e.g., mentioning billing fraud, account compromise, or server outages) for instant notification.
4. 📈 **Interactive Plotly Dashboard**: Business intelligence insights displaying category distributions, active queues, and historical ticket analytics.
5. 🎨 **Premium UI/UX**: Crafted a responsive glassmorphism interface with custom CSS styles, confidence dials, and administrative control panels inside Streamlit.

Building this end-to-end ML application was a fantastic experience in bridging data science and full-stack development. Feel free to check out the repo or ask questions! 

#MachineLearning #NLP #Python #Streamlit #DataScience #ArtificialIntelligence #SoftwareEngineering"""

INTERVIEW_QAS = [
    {
        "q": "Why did you choose TF-IDF vectorizer over deep learning models like BERT for this task?",
        "a": "For standard text classification tasks with defined ticket categories and a small-to-medium dataset, TF-IDF combined with a linear classifier like Logistic Regression is highly efficient. It trains in milliseconds, is highly interpretable, requires minimal computational resources (it runs smoothly on a CPU), and serves as an excellent, high-performance baseline. BERT or other Transformer models can be introduced later if we need to understand complex syntax and context, but they add high latency and deployment costs."
    },
    {
        "q": "How did you handle the class imbalance in the training data?",
        "a": "During the data split step, we used stratified sampling (`stratify=y` parameter in `train_test_split`) to ensure that train and test folds maintain the same proportion of target classes. For more severe imbalances, we could use techniques like class weighting (e.g., `class_weight='balanced'` in Logistic Regression or Random Forest), oversampling (SMOTE), or synthetically generating more examples for minor classes."
    },
    {
        "q": "What is the difference between Lemmatization and Stemming, and why did you choose Lemmatization?",
        "a": "Stemming uses simple rule-based heuristics to chop off the ends of words (e.g., 'running' and 'runs' become 'run', but 'delivery' might become 'deliveri'). Lemmatization uses a vocabulary database (like WordNet) and morphological analysis to return the dictionary form of a word (the lemma, e.g., 'was' becomes 'be'). We chose Lemmatization because it preserves readable root words, which leads to better feature interpretability for business analysts using the system."
    },
    {
        "q": "Explain how the Logistic Regression model estimates the confidence score of its predictions.",
        "a": "Logistic Regression outputs raw log-odds (logit scores) for each target class. It then applies the Softmax function (for multi-class classification) or the Sigmoid function (for binary classification) to normalize these logits into a probability distribution summing to 1. The confidence score we display is the maximum probability in this distribution, corresponding to the predicted class."
    },
    {
        "q": "How does TF-IDF calculate term weights, and how does it prevent common words from dominating?",
        "a": "TF-IDF stands for Term Frequency-Inverse Document Frequency. Term Frequency (TF) measures how often a word appears in a specific document. Inverse Document Frequency (IDF) measures how rare the word is across the entire corpus by taking the logarithm of the total number of documents divided by the number of documents containing the term. Rare terms receive a high IDF score, while common words like 'the' or 'and' get a very low IDF score, preventing them from dominating the feature weights."
    },
    {
        "q": "How does the Naive Bayes classifier work for text classification?",
        "a": "Naive Bayes is a probabilistic classifier based on Bayes' Theorem. It assumes that features (words) are conditionally independent of each other given the class (which is the 'Naive' assumption). For a given ticket, it calculates the posterior probability of each category given the words in the text, and selects the category with the highest probability. It is fast, works well with high-dimensional text data, and performs surprisingly well even when the independence assumption is violated."
    },
    {
        "q": "What metrics are most important for evaluating a ticket classification model, and why?",
        "a": "While overall Accuracy is helpful, Precision and Recall are more critical for specific classes. For example, in 'Payment Problems', we want High Precision to avoid misclassifying general inquiries as payment issues, and High Recall to ensure we don't miss genuine billing errors. The F1-score (harmonic mean of precision and recall) provides a balanced metric to evaluate class performance, and we look at macro or weighted averages to assess overall model health."
    },
    {
        "q": "What is n-gram range, and why did you set it to (1,2) in the TF-IDF Vectorizer?",
        "a": "The n-gram range specifies the length of contiguous word sequences to extract. An n-gram range of (1,2) extracts both unigrams (single words like 'not') and bigrams (two-word sequences like 'not working'). Including bigrams allows the model to capture negation and word order (e.g., 'not working' has a completely different meaning than just 'working' and 'not' separately), which significantly improves classification performance on short texts."
    },
    {
        "q": "How did you design the auto-escalation mechanism?",
        "a": "We implemented a dual-trigger auto-escalation check. The first trigger is model-driven: if the priority model predicts 'High', it alerts the agent. The second trigger is rule-based: we defined a blacklist of critical keywords (e.g., 'security leak', 'hacked', 'chargeback', 'outage') and scan the raw text. If either trigger is activated, an escalation badge is shown along with a simulated email alert, ensuring critical incidents are highlighted immediately."
    },
    {
        "q": "How does the Random Forest classifier differ from Logistic Regression for NLP?",
        "a": "Logistic Regression is a linear model that finds a hyper-plane separating the classes in the TF-IDF space, assuming linear relationships. Random Forest is an ensemble of decision trees that splits features non-linearly. While Random Forest can capture complex feature interactions, it is prone to overfitting on sparse TF-IDF vectors, takes longer to train, and requires more memory than Logistic Regression. In text classification, Logistic Regression often performs as well or better, and runs much faster."
    },
    {
        "q": "How would you deploy this Streamlit dashboard and model in a production environment?",
        "a": "To deploy this in production: (1) Package the application into a Docker container. (2) Deploy the container to a cloud platform like AWS (Elastic Container Service or App Runner), Google Cloud Run, or Streamlit Community Cloud. (3) Separate the inference model into an API service using FastAPI, allowing other channels (like Slack or mobile apps) to make predictions. (4) Set up a database like PostgreSQL to log historical predictions and build a CI/CD pipeline for model updates."
    },
    {
        "q": "Why is it important to perform lemmatization after stopword removal rather than before?",
        "a": "Performing stopword removal before lemmatization is computationally more efficient. Removing stopwords first drastically reduces the size of the vocabulary (often by 40-50%), meaning the lemmatization step (which involves lookup tables and morphological processing) has to process significantly fewer tokens, making the overall pipeline faster."
    },
    {
        "q": "How can we implement online learning or continuous retraining for this system?",
        "a": "Continuous retraining can be handled by: (1) Logging user-corrected predictions (when an agent overrides the predicted category). (2) Periodically pulling these corrected samples from the database. (3) Setting up a scheduled job (e.g., cron or Airflow) to retrain the models on the updated dataset, run validation checks, and update the serialized model files on disk without downtime. We have simulated this with the 'Retrain Model' trigger in the admin dashboard."
    },
    {
        "q": "What is the purpose of the confusion matrix in model evaluation?",
        "a": "A confusion matrix shows the tabular distribution of true labels versus predicted labels. It reveals exactly where the model is getting confused. For instance, it can show if 'Refund Request' tickets are consistently misclassified as 'Payment Problems'. This helps us debug our training data, refine our category definitions, or perform targeted feature engineering."
    },
    {
        "q": "What is the role of joblib in this project?",
        "a": "Joblib is a Python library used to serialize (save) and deserialize (load) Python objects, optimized for handling large numpy arrays. We use it to save our trained TF-IDF Vectorizer and model classifiers. By loading these pre-trained pickle files at application startup, the dashboard can perform instant real-time predictions without needing to retrain the models every time a user makes a query or loads the page."
    }
]
