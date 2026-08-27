# 🌐 Life Satisfaction Prediction using Machine Learning & Explainable AI (XAI)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-success.svg?logo=githubpages&logoColor=white)](https://muntasir-shawon.github.io/Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20World%20Happiness%20Report-20BEFF.svg?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/unsdsn/world-happiness)
[![Framework](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-orange.svg)](https://scikit-learn.org/)
[![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP-purple.svg)](https://shap.readthedocs.io/)

> 🚀 **Live Interactive Web App**: **[https://muntasir-shawon.github.io/Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI/](https://muntasir-shawon.github.io/Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI/)**  
> Anyone can now interactively adjust socio-economic indicators, predict subjective life satisfaction, and inspect instant Explainable AI (SHAP) feature attributions directly in the browser!

---

## 📌 Table of Contents
- [🌟 Live Web Application](#-live-web-application)
- [Project Overview](#-project-overview)
- [Real-World Kaggle Dataset](#-real-world-kaggle-dataset)
- [System Architecture](#-system-architecture)
- [Machine Learning Benchmark Results](#-machine-learning-benchmark-results)
- [Explainable AI (SHAP) Analysis](#-explainable-ai-shap-analysis)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Interactive Usage Guide](#-interactive-usage-guide)
- [Citations & Acknowledgements](#-citations--acknowledgements)

---

## 📖 Project Overview

Subjective well-being is increasingly recognized by international organizations (UN SDSN, OECD, WHO, World Bank) as a vital index of societal progress beyond gross domestic product. This project leverages the real-world **Gallup World Poll panel dataset (2005–2020)** published via Kaggle to:

1. **Model Continuous Life Satisfaction**: Predict national average **Cantril Life Ladder** scores on a continuous $0.0 - 10.0$ scale ($R^2 = 0.8883$).
2. **Classify Satisfaction Tiers**: Classify countries/populations into `Low` ($< 4.80$), `Medium` ($4.80 - 6.20$), and `High` ($> 6.20$) well-being tiers ($84.36\%$ accuracy).
3. **Deliver Mathematical Interpretability**: Apply **SHAP (SHapley Additive exPlanations)** to uncover non-linear interactions, regional baselines, and individual country case studies.

---

## 📊 Real-World Kaggle Dataset

- **Source**: [Kaggle: World Happiness Report (UN SDSN)](https://www.kaggle.com/datasets/unsdsn/world-happiness) & [Kaggle: World Happiness Panel Dataset](https://www.kaggle.com/datasets/mathurinache/world-happiness-report) / [UN SDSN & Gallup World Poll](https://worldhappiness.report/)
- **Sample Size**: 1,949 country-year observations across 166 sovereign nations.

| Feature Name | Type | Description |
| :--- | :--- | :--- |
| `Life_Satisfaction_Score` | Continuous Target | Cantril Life Ladder subjective well-being score ($2.375 - 8.019$). |
| `Satisfaction_Level` | Categorical Target | `Low` ($29.9\%$), `Medium` ($43.1\%$), `High` ($27.0\%$). |
| `Log_GDP_per_Capita` | Continuous | Natural log of GDP per capita in constant 2017 PPP dollars. |
| `Social_Support` | Continuous | Binary national average of having friends/family to rely on in times of need. |
| `Healthy_Life_Expectancy`| Continuous | Healthy life expectancy at birth in years (WHO data). |
| `Freedom_Life_Choices` | Continuous | Autonomy and satisfaction with freedom to make life choices. |
| `Generosity` | Continuous | Residual of charitable donations regressed on GDP. |
| `Perceptions_of_Corruption` | Continuous | Perceived corruption across public administration and business. |
| `Positive_Affect` | Continuous | Frequency of positive daily emotional experiences (laughter, enjoyment). |
| `Negative_Affect` | Continuous | Frequency of negative daily emotional experiences (worry, sadness, anger). |
| `Regional_Indicator` | Categorical | Geographic region (Western Europe, Latin America, East Asia, etc.). |

> 📘 Full variable details and measurement units are documented in [`data/data_dictionary.md`](data/data_dictionary.md).

---

## 🏗 System Architecture

```mermaid
flowchart TD
    A[Real Kaggle World Happiness & Gallup Poll Data] --> B[Imputation & Scaling Pipeline]
    B --> C[Feature Engineering & 80/20 Stratified Split]
    C --> D1[Regression Track: Life Ladder Score 0-10]
    C --> D2[Classification Track: Low / Medium / High]
    D1 --> E1[Model Zoo: Extra Trees, SVR, RF, XGBoost, LGBM, Ridge, Lasso]
    D2 --> E2[Classifiers: Random Forest, Gradient Boosting, XGBoost, LGBM, Logistic Regression]
    E1 --> F1[Best Regression: Extra Trees R²=0.8883, RMSE=0.3760]
    E2 --> F2[Best Classifier: Random Forest Acc=84.36%, F1=0.8441]
    F1 --> G[TreeExplainer SHAP Engine]
    G --> H1[Global Beeswarm & Ranking Plots]
    G --> H2[Dependence Interaction Plots]
    G --> H3[Country Profile Waterfall Case Studies]
    G --> I[Interactive Prediction API & CLI]
```

---

## 📈 Machine Learning Benchmark Results

### 1. Regression Models (Target: `Life_Satisfaction_Score` [1.0 - 10.0])

| Rank | Model | $R^2$ Score | RMSE | MAE | Pearson $r$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | **Extra Trees Regressor** | **0.8883** | **0.3760** | **0.2804** | **0.9436** |
| 🥈 | **Support Vector Regressor (SVR)** | **0.8841** | **0.3832** | **0.2959** | **0.9412** |
| 🥉 | **Random Forest Regressor** | **0.8731** | **0.4008** | **0.3062** | **0.9352** |
| 4 | **XGBoost Regressor** | 0.8542 | 0.4297 | 0.3298 | 0.9253 |
| 5 | **LightGBM Regressor** | 0.8514 | 0.4338 | 0.3357 | 0.9237 |
| 6 | **Gradient Boosting** | 0.8506 | 0.4349 | 0.3290 | 0.9231 |
| 7 | **Ridge Regression** | 0.7863 | 0.5202 | 0.3978 | 0.8879 |
| 8 | **Lasso Regression** | 0.7728 | 0.5363 | 0.4188 | 0.8810 |

### 2. Classification Models (Target: `Satisfaction_Level` [Low, Medium, High])

| Rank | Classifier | Test Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | **Random Forest Classifier** | **84.36%** | **0.8455** | **0.8436** | **0.8441** |
| 🥈 | **Gradient Boosting Classifier**| **81.79%** | **0.8194** | **0.8179** | **0.8184** |
| 🥉 | **XGBoost Classifier** | **81.03%** | **0.8118** | **0.8103** | **0.8108** |
| 4 | **LightGBM Classifier** | 80.77% | 0.8090 | 0.8077 | 0.8081 |
| 5 | **Logistic Regression** | 76.67% | 0.7716 | 0.7667 | 0.7679 |

---

## 🔍 Explainable AI (SHAP) Analysis

### 1. Global Drivers of Global Well-Being
- **Economic & Health Foundations**: `Log_GDP_per_Capita` and `Healthy_Life_Expectancy` have the highest mean $|SHAP|$ values ($+1.15$ to $+1.20$ score contribution for top-tier nations).
- **Social Safety Net**: `Social_Support` provides critical resilience, preventing satisfaction drops in economic downturns.
- **Freedom & Positive Affect**: Daily joy (`Positive_Affect`) and autonomy (`Freedom_Life_Choices`) provide substantial additive boosts.

### 2. Local Country Profile Case Studies
- **High Satisfaction Nation (Predicted: 7.55 / 10.0)**:
  - *Boosters*: `Log_GDP_per_Capita` (+1.18 pts), `Healthy_Life_Expectancy` (+0.34 pts), `Social_Support` (+0.20 pts), `Positive_Affect` (+0.16 pts).
- **Vulnerable Nation (Predicted: 4.18 / 10.0)**:
  - *Detractors*: `Log_GDP_per_Capita` (-0.69 pts), `Healthy_Life_Expectancy` (-0.42 pts), `Social_Support` (-0.14 pts).

---

## 📁 Repository Structure

```
Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI/
├── data/
│   ├── life_satisfaction_dataset.csv     # Curated real-world Kaggle dataset (1949 rows)
│   └── data_dictionary.md                # Comprehensive data schema & definitions
├── notebooks/
│   └── 01_life_satisfaction_ml_xai_pipeline.ipynb  # Interactive Jupyter workflow
├── src/
│   ├── __init__.py                       # Package init
│   ├── data_loader.py                   # Data ingestion and train/test splitting
│   ├── preprocess.py                    # TabularPreprocessor with SimpleImputer & Scaler
│   ├── train_models.py                  # Model training and benchmark suite
│   ├── evaluate.py                      # Metrics and chart visualization generator
│   ├── xai_explainer.py                 # SHAP TreeExplainer global & local analysis
│   └── predict.py                       # Inference & feature attribution engine
├── models/
│   ├── best_regression_model.pkl        # Serialized Extra Trees Regressor
│   ├── best_classification_model.pkl    # Serialized Random Forest Classifier
│   ├── shap_tree_model.pkl              # Fitted TreeExplainer model
│   └── preprocessor.pkl                 # Fitted transformer pipeline
├── reports/
│   ├── figures/                         # High-res generated diagnostic figures
│   │   ├── 01_target_distribution.png
│   │   ├── 02_correlation_matrix.png
│   │   ├── 03_model_performance_comparison.png
│   │   ├── 04_actual_vs_predicted.png
│   │   ├── 05_confusion_matrix.png
│   │   ├── 06_shap_summary_beeswarm.png
│   │   ├── 07_shap_feature_importance_bar.png
│   │   ├── 08_shap_dependence_gdp_social.png
│   │   ├── 09_shap_dependence_health_freedom.png
│   │   ├── 10_shap_waterfall_high_satisfaction.png
│   │   └── 11_shap_waterfall_low_satisfaction.png
│   └── metrics_summary.json             # Benchmark metrics JSON
├── scripts/
│   ├── download_and_curate_real_data.py # Automated Kaggle dataset downloader
│   └── generate_notebook.py             # Notebook synthesis script
├── app.py                               # Interactive CLI demo app
├── requirements.txt                     # Dependencies
├── .gitignore                           # Ignored files
└── README.md                            # Documentation
```

---

## 💻 Installation & Quickstart

```bash
# 1. Clone repository
git clone https://github.com/Muntasir-Shawon/Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI.git
cd Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train all models
python src/train_models.py

# 4. Generate SHAP Explainability plots
python src/xai_explainer.py

# 5. Run the interactive prediction demo
python app.py --demo
```

---

## 🎯 Interactive Usage Guide

```python
from src.predict import LifeSatisfactionPredictor

predictor = LifeSatisfactionPredictor()

country_profile = {
    'Regional_Indicator': 'Western Europe',
    'Year': 2024,
    'Log_GDP_per_Capita': 10.85,
    'Social_Support': 0.95,
    'Healthy_Life_Expectancy': 73.5,
    'Freedom_Life_Choices': 0.94,
    'Generosity': 0.15,
    'Perceptions_of_Corruption': 0.20,
    'Positive_Affect': 0.80,
    'Negative_Affect': 0.18
}

result = predictor.predict(country_profile)
print(f"Predicted Score : {result['predicted_score']} / 10.0")
print(f"Satisfaction Tier: {result['satisfaction_level']}")
```

---

## 📚 Citations & Acknowledgements

- **Author**: [Muntasir Shawon](https://github.com/Muntasir-Shawon)
- **Dataset**: [World Happiness Report on Kaggle (UN SDSN)](https://www.kaggle.com/datasets/unsdsn/world-happiness) & [Kaggle Panel Dataset](https://www.kaggle.com/datasets/mathurinache/world-happiness-report) / [Gallup World Poll](https://www.gallup.com/analytics/318875/global-happiness-center.aspx)
- **XAI Framework**: *Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.*
