# IPL Match Outcome Prediction — ML Pipeline

**80%+ prediction accuracy** using ensemble ML models on historical IPL match data

---

## Project Overview

Built an end-to-end machine learning pipeline to predict IPL cricket match outcomes from structured historical data. The project covers the full data science lifecycle — from raw data ingestion and cleaning through to model training, evaluation, and explainability analysis using SHAP.

---

## Results

| Model | Accuracy |
|---|---|
| XGBoost | **80%+** |
| Random Forest | Competitive |
| Logistic Regression | Baseline |

- Applied **SHAP analysis** to identify which features most influenced match outcomes
- Cross-validated all models to ensure generalisability
- Compared multiple algorithms systematically with consistent evaluation metrics

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3 |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Visualisation | Matplotlib, Seaborn |
| Environment | Jupyter Notebook |

---

## 📁 Repository Structure

```
Analytics-ML/
│
├── data/                        # Raw and processed datasets
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory data analysis
│   ├── 02_preprocessing.ipynb   # Cleaning & feature engineering
│   └── 03_modelling.ipynb       # Model training & evaluation
├── src/
│   └── pipeline.py              # Reusable ML pipeline functions
├── outputs/
│   └── shap_analysis/           # SHAP plots and feature importance
└── README.md
```
---

## Key Steps

### 1. Data Cleaning & Preprocessing
- Handled missing values, outliers, and inconsistent team/venue naming
- Encoded categorical features (teams, venues, toss decisions)
- Normalised numerical features for model compatibility

### 2. Feature Engineering
- Derived match context features: toss advantage, home ground, recent form
- Created rolling performance averages for batting and bowling
- Engineered head-to-head historical win rates between teams

### 3. Model Training & Evaluation
- Trained Logistic Regression (baseline), Random Forest, and XGBoost
- Used stratified k-fold cross-validation to prevent data leakage
- Evaluated with accuracy, precision, recall, F1-score, and ROC-AUC

### 4. Explainability (SHAP)
- Applied SHAP values to understand feature contributions at both global and individual prediction level
- Identified toss decision, venue, and team recent form as top predictors

---

## 📊 Sample Visualisations

<img width="660" height="346" alt="Screenshot 2026-02-25 at 6 46 50 pm" src="https://github.com/user-attachments/assets/7e317657-5804-45f2-b0b4-ffbb34245bf8" />


---

## 🚀 How to Run

```bash
# Clone the repo
git clone https://github.com/SunnyShedgeDS/Analytics-ML.git
cd Analytics-ML

# Install dependencies
pip install -r requirements.txt

# Run notebooks in order
jupyter notebook notebooks/01_EDA.ipynb
```

---

## 👤 Author

**Sunny Anil Shedge**  
MSc Data Science (Distinction) — University of Sussex  
[LinkedIn](https://linkedin.com/in/sunnyshedge) · [GitHub](https://github.com/SunnyShedgeDS)
