# Intelligent Financial Fraud Detection Agent

### AI-Powered Transaction Monitoring and Fraud Investigation Dashboard

## 1. Project Overview

The Intelligent Financial Fraud Detection Agent is a machine learning and deep learning-based application designed to identify potentially fraudulent financial transactions.

The system analyzes transaction data, predicts fraud probabilities, calculates risk scores, explains important contributing features, and generates alerts for transactions requiring further investigation.

It combines machine learning models with controlled investigation and alert-management workflows through an interactive Flask dashboard.

## 2. Project Objectives

- Detect potentially fraudulent financial transactions.
- Compare Random Forest and Artificial Neural Network (ANN) models.
- Calculate transaction risk scores.
- Provide feature-level explanations for predictions.
- Automate investigation report generation.
- Generate critical and warning alerts.
- Maintain alert history and investigation records.
- Provide an interactive dashboard for monitoring transactions.

## 3. Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Chart.js |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Model Storage | Pickle, Keras |
| Database / Storage | CSV-based reports and project database |
| Development Tools | VS Code, Git, GitHub |

## 4. Machine Learning Models

### Random Forest Classifier

The Random Forest model is trained to classify transactions as legitimate or fraudulent.

- Uses class-weight balancing.
- Uses an optimized classification threshold.
- Evaluated using precision, recall, F1-score, and Average Precision.

### Artificial Neural Network (ANN)

The ANN model uses multiple dense layers, ReLU activation, dropout regularization, and a sigmoid output layer.

- Implemented using TensorFlow and Keras.
- Uses class weights to address class imbalance.
- Uses early stopping during training.
- Evaluated using classification metrics and Precision-Recall AUC.

## 5. Model Evaluation

The following results were obtained on the shared held-out test dataset.

| Metric | Random Forest | ANN |
|---|---:|---:|
| Accuracy | 99.94% | 99.93% |
| Precision | 84.62% | 83.87% |
| Recall | 77.46% | 73.24% |
| F1-Score | 80.88% | 78.20% |
| Average Precision | 0.7900 | 0.6534 |

Random Forest performed better than ANN on this evaluation split.

## 6. System Features

### Transaction Monitoring Dashboard
- Upload transaction CSV files.
- Select a trained prediction model.
- Generate fraud predictions.
- Display transaction risk scores.
- View prediction summaries.

### Investigation Agent
- Analyze suspicious transactions.
- Calculate risk scores.
- Identify influential features using local median-reference feature sensitivity.
- Generate investigation explanations.
- Save investigation reports and history.

### Fraud Alert Manager
- Generate critical alerts for high-priority transactions.
- Generate warning alerts for medium-priority transactions.
- Prevent repeated matching alerts.
- Preserve existing alert IDs and statuses.
- Maintain alert history.

### Alert Management Dashboard
- View total, critical, and warning alerts.
- Filter alerts by severity and status.
- Search alert records.
- Update alert status.
- Review resolved alerts.

## 7. Risk Classification

| Risk Score | Priority | Alert Severity |
|---|---|---|
| Below 30 | LOW | No alert |
| 30 to below 70 | MEDIUM | WARNING |
| 70 and above | HIGH | CRITICAL |

## 8. Project Workflow

1. Load transaction dataset.
2. Clean and preprocess the data.
3. Train Random Forest and ANN models.
4. Evaluate model performance.
5. Upload transaction records through the dashboard.
6. Generate fraud predictions.
7. Calculate transaction risk scores.
8. Run the investigation agent.
9. Generate fraud alerts.
10. Manage alert statuses and review history.

## 9. Installation and Execution

### Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Intelligent-Fraud-Detection
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Start the Flask application

```bash
python app.py
```

Open the application:

```text
http://127.0.0.1:5000
```

### Run the investigation agent

```bash
python agents/investigation_agent.py
```

### Run the fraud alert manager

```bash
python agents/alert_manager.py
```

## 10. Project Structure

```text
Intelligent-Fraud-Detection/
│
├── agents/
│   ├── investigation_agent.py
│   └── alert_manager.py
│
├── data/
│   ├── creditcard.csv
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── day5_preprocessing.py
│   ├── day6_ann_training.py
│   └── model_comparison.py
│
├── models/
│   ├── random_forest_optimized.pkl
│   ├── ann_fraud_model.keras
│   ├── day5_scaler.pkl
│   └── day5_feature_names.pkl
│
├── reports/
│   ├── latest_predictions.csv
│   ├── investigation_report.csv
│   ├── investigation_history.csv
│   ├── latest_alerts.csv
│   └── alert_history.csv
│
├── templates/
│   └── index.html
│
├── static/
│   └── css/
│       └── style.css
│
├── app.py
├── requirements.txt
└── README.md
```

## 11. Dataset

The project uses the Credit Card Fraud Detection dataset.

- Original records: 284,807
- Original features: 30 input features
- Target column: `Class`
- Class 0: Legitimate transactions
- Class 1: Fraudulent transactions

The dataset contains a highly imbalanced distribution of legitimate and fraudulent transactions.

## 12. Disclaimer

This project is developed for academic and educational purposes. Model predictions are intended to support fraud analysis and should not replace professional financial risk assessment or human investigation.

---

**Project:** Intelligent Financial Fraud Detection Agent  
**Category:** Machine Learning, Deep Learning, Financial Fraud Detection  
**Application:** AI-Powered Transaction Monitoring Dashboard