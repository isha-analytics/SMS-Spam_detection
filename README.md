🛡️ SMS Spam Detection Using Support Vector Machine (SVM)

📌 Project Overview

SMS Spam Detection is a Machine Learning project that classifies SMS messages into two categories:

- Ham: Normal or legitimate messages.
- Spam: Unwanted or promotional messages.

This project uses Support Vector Machine (SVM) with TF-IDF vectorization to identify spam messages. A Streamlit web application allows users to enter an SMS message and check whether it is spam or ham.

🎯 Project Objectives

- Analyze and clean SMS message data.
- Explore the distribution of spam and ham messages.
- Convert text messages into numerical features using TF-IDF.
- Train a Support Vector Machine classification model.
- Evaluate model performance using classification metrics.
- Build an interactive Streamlit application for real-time predictions.

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- TF-IDF Vectorizer
- Support Vector Machine (SVM)
- Joblib
- Streamlit
- Jupyter Notebook

📂 Dataset

Dataset: SMS Spam Collection Dataset

The dataset contains SMS messages labeled as:

- Ham
- Spam

After data cleaning and removing duplicate records, the dataset contains 5,169 messages.

⚙️ Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Label Encoding
5. Train-Test Split
6. Text Vectorization using TF-IDF
7. Model Training using SVM
8. Model Evaluation
9. Model Saving using Joblib
10. Streamlit Application Development

🤖 Machine Learning Model

Algorithm: Support Vector Machine (SVM)

Kernel: Linear

TF-IDF (Term Frequency-Inverse Document Frequency) is used to convert text messages into numerical features before training the model.

📊 Model Performance

The model achieved the following results on the test dataset:

Evaluation Metric - Score
Accuracy - 97.97%
Precision - 98.25%
Recall - 85.50%
F1 Score - 91.43%
ROC-AUC - 99.35%

Confusion Matrix

| Predicted Ham| Predicted Spam
Actual Ham| 901| 2
Actual Spam| 19| 112

🌐 Streamlit Web Application

The project includes an interactive Streamlit application with three main sections:

1. Home Dashboard

- Total number of messages
- Ham and Spam message counts
- Data visualization using charts
- Project overview

2. Model Performance

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

3. Predict SMS

- Enter any SMS message.
- Click the prediction button.
- Get the result: Spam or Ham.


