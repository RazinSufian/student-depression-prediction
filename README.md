# 🧠 Student Depression Prediction Using Machine Learning

A comprehensive machine learning project that predicts depression in university students by comparing **7 classification models**, exploring the impact of **PCA dimensionality reduction**, and handling an imbalanced dataset.

## 📋 Project Overview

This project tackles the important task of **predicting student depression** using a dataset of **~28,000 student records** with features covering academic performance, lifestyle, work pressure, financial stress, and more. Depression status is a binary target (0 = No, 1 = Yes).

### Key Highlights
- **28K+ student records** with comprehensive preprocessing
- **Imbalanced dataset handling** with thoughtful data cleaning
- **7 ML models** trained on both original and PCA-reduced features
- **PCA analysis** to evaluate dimensionality reduction impact on model performance
- **Side-by-side comparison** of all models with and without PCA

## 🧠 Models Implemented

| # | Model | Type |
|---|-------|------|
| 1 | Logistic Regression | Linear classifier |
| 2 | XGBoost | Gradient boosting |
| 3 | Random Forest | Ensemble (bagging) |
| 4 | SVM (Support Vector Machine) | Kernel-based classifier |
| 5 | K-Nearest Neighbors (KNN) | Instance-based learning |
| 6 | Decision Tree | Tree-based classifier |
| 7 | Naive Bayes (Gaussian) | Probabilistic classifier |

> Every model is trained **twice** — once on the original features, once on PCA-reduced features — to evaluate the effect of dimensionality reduction.

## 📊 Pipeline

```
Data Loading → Cleaning → Encoding (Binary + One-Hot) → Feature Mapping → Correlation Analysis → Train/Test Split → Scaling → Model Training → PCA → PCA Model Training → Comparison
```

### Preprocessing Steps
1. **Drop** irrelevant columns (ID, Profession)
2. **Drop** rows with minimal null values in CGPA & Financial Stress
3. **Impute** Job Satisfaction nulls with 0 (null when work pressure = 0)
4. **Binary encoding** for binary categorical features
5. **One-hot encoding** for multi-class categorical features
6. **Ordinal mapping** for ranked columns (e.g., Sleep Duration, Dietary Habits)
7. **Feature scaling** with StandardScaler / MinMaxScaler

### Evaluation Metrics (for each model)
- Accuracy Score
- Confusion Matrix (with heatmap visualization)
- Classification Report (Precision, Recall, F1-Score)
- Bar chart comparison across all models

## 📂 Project Structure

```
student-depression-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── depression_prediction.ipynb          # Main Jupyter notebook
├── data/
│   └── student_depression_dataset.csv   # Dataset (~28K records)
└── reports/
    └── project_report.pdf               # Detailed project report
```

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- Jupyter Notebook or Google Colab

### Installation

```bash
# Clone the repository
git clone https://github.com/RazinSufian/student-depression-prediction.git
cd student-depression-prediction

# Install dependencies
pip install -r requirements.txt

# Launch the notebook
jupyter notebook depression_prediction.ipynb
```

## 🛠️ Tech Stack

- **Python** — Core programming language
- **Pandas & NumPy** — Data manipulation and analysis
- **Matplotlib & Seaborn** — Data visualization
- **Scikit-learn** — Classical ML models, PCA, and preprocessing
- **XGBoost** — Gradient boosting classifier

## 📄 License

This project is available for educational and portfolio purposes.
