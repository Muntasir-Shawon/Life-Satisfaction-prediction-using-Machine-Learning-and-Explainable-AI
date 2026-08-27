# 🌐 Life Satisfaction Prediction using Machine Learning & Explainable AI (XAI)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20LightGBM-orange.svg)](https://scikit-learn.org/)
[![XAI](https://img.shields.io/badge/Explainable%20AI-SHAP-purple.svg)](https://shap.readthedocs.io/)
[![Status](https://img.shields.io/badge/Status-Completed%20%26%20Verified-success.svg)]()

> A robust, end-to-end Machine Learning and Explainable AI framework to predict subjective well-being (Life Satisfaction Score and Tier) from multi-dimensional socio-economic, health, psychological, environmental, and governance indicators.

---

## 📌 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Dataset Overview](#-dataset-overview)
- [Machine Learning Benchmark Results](#-machine-learning-benchmark-results)
- [Explainable AI (XAI) Insights](#-explainable-ai-xai-insights)
- [Repository Structure](#-repository-structure)
- [Installation & Quickstart](#-installation--quickstart)
- [Usage Guide](#-usage-guide)
- [Author & Acknowledgements](#-author--acknowledgements)

---

## 📖 Project Overview

Subjective well-being and life satisfaction are fundamental markers of human prosperity. While traditional economics often measures progress solely via GDP, modern research (such as the **OECD Better Life Index** and **UN World Happiness Report**) proves that life satisfaction is a multi-dimensional construct driven by mental health, interpersonal relationships, work-life equilibrium, financial security, and institutional trust.

This repository delivers:
1. A **clean, multi-dimensional dataset** ($N=3,000$) encompassing 25+ socio-economic, physical, psychological, and governance features.
2. Dual-objective modeling:
   - **Continuous Regression**: Predicting exact Life Satisfaction score ($1.0 - 10.0$).
   - **Multi-Class Classification**: Classifying satisfaction tiers (`Low`, `Medium`, `High`).
3. **Explainable AI (XAI)** using **SHAP (SHapley Additive exPlanations)** to uncover both global well-being drivers and personalized local case studies.

---

## 🚀 Key Features

- 🔬 **Comprehensive Model Zoo**: Benchmarks 8+ algorithms including Ridge, Lasso, SVR, Random Forest, Extra Trees, Gradient Boosting, XGBoost, and LightGBM.
- 🧩 **Modular Clean Architecture**: Decoupled modules for data loading, preprocessing, model training, evaluation, XAI, and inference.
- 🔍 **In-Depth Model Interpretability**:
  - **Global SHAP Beeswarm & Bar Plots** for feature importance and directionality.
  - **Interaction & Dependence Plots** for non-linear effects (e.g. Income vs. Financial Stress, Mental Health vs. Social Support).
  - **Local Waterfall Attributions** illustrating why specific profiles score high or low.
- ⚡ **Interactive Inference Tool**: Fast CLI and Python API to evaluate custom profiles and immediately view top boosters and detractors.
- 📓 **Executable Jupyter Notebook**: Full step-by-step reproducible pipeline.

---

## 🏗 System Architecture

```mermaid
flowchart TD
    A[Raw Multi-Dimensional Survey Data] --> B[Data Preprocessing & Scaling Pipeline]
    B --> C[Feature Engineering & Train/Test Split]
    C --> D1[Regression Track: Score 1.0 - 10.0]
    C --> D2[Classification Track: Low / Medium / High]
    D1 --> E1[Model Zoo: Ridge, Lasso, SVR, RF, XGB, LGBM]
    D2 --> E2[Classifiers: Logistic Regression, RF, XGB, LGBM]
    E1 --> F1[Best Model Evaluation & Serialization]
    E2 --> F2[Classification Metrics & Confusion Matrix]
    F1 --> G[TreeExplainer SHAP Engine]
    G --> H1[Global Beeswarm & Feature Rankings]
    G --> H2[Dependence & Interaction Analysis]
    G --> H3[Local Waterfall Case Studies]
    G --> I[Interactive Prediction API & CLI]
```

---

## 📊 Dataset Overview

The dataset contains $3,000$ individual observations with $25$ predictive indicators across $6$ core life domains.

| Domain | Key Variables |
| :--- | :--- |
| **Demographics** | `Age`, `Gender`, `Education_Level`, `Urban_Rural` |
| **Economics** | `Monthly_Income_USD`, `Employment_Status`, `Financial_Stress_Index` |
| **Health & Mind** | `Physical_Health_Score`, `Mental_Health_Index`, `Sleep_Hours_Per_Night`, `Healthcare_Access_Rating` |
| **Social & Family** | `Social_Support_Score`, `Family_Relationship_Quality`, `Community_Involvement_Score`, `Generosity_Index` |
| **Work & Daily Life**| `Weekly_Working_Hours`, `Work_Life_Balance_Score`, `Job_Satisfaction_Score`, `Commute_Time_Minutes` |
| **Governance & Env** | `Freedom_Life_Choices`, `Perception_of_Corruption`, `Trust_in_Institutions`, `Safety_Security_Index`, `Environmental_Quality_Score`, `Air_Quality_Index` |

> 📘 Full schema details, variable definitions, and ranges are documented in [`data/data_dictionary.md`](data/data_dictionary.md).

---

## 📈 Machine Learning Benchmark Results

### 1. Regression Models (Target: `Life_Satisfaction_Score` [1.0 - 10.0])

| Model | $R^2$ Score | RMSE | MAE | Pearson $r$ |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **Lasso Regression** | **0.5443** | **0.5407** | **0.4265** | **0.7387** |
| 🥈 **Ridge Regression** | 0.5370 | 0.5451 | 0.4306 | 0.7328 |
| 🥉 **XGBoost Regressor** | 0.5041 | 0.5641 | 0.4431 | 0.7102 |
| **LightGBM Regressor** | 0.4940 | 0.5698 | 0.4486 | 0.7032 |
| **Gradient Boosting** | 0.4794 | 0.5780 | 0.4524 | 0.6925 |
| **Random Forest** | 0.4607 | 0.5883 | 0.4625 | 0.6831 |
| **Extra Trees** | 0.4441 | 0.5972 | 0.4685 | 0.6728 |
| **Support Vector Regressor** | 0.4335 | 0.6029 | 0.4858 | 0.6639 |

### 2. Classification Models (Target: `Satisfaction_Level` [Low, Medium, High])

| Classifier | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: |
| 🥇 **XGBoost Classifier** | **60.67%** | **0.6149** | **0.6067** | **0.6050** |
| 🥈 **Logistic Regression** | 60.50% | 0.6127 | 0.6050 | 0.6031 |
| 🥉 **Random Forest Classifier** | 60.17% | 0.6380 | 0.6017 | 0.5847 |
| **LightGBM Classifier** | 59.67% | 0.6020 | 0.5967 | 0.5945 |
| **Gradient Boosting** | 59.17% | 0.5975 | 0.5917 | 0.5899 |

---

## 🔍 Explainable AI (XAI) Insights

### 1. Global Interpretability (SHAP Summary Beeswarm & Feature Importance)
The SHAP analysis reveals the hierarchy of factors governing life satisfaction:
- **Primary Positive Drivers**: `Mental_Health_Index`, `Social_Support_Score`, `Family_Relationship_Quality`, and `Physical_Health_Score` exert the largest positive influence.
- **Detractors**: High `Financial_Stress_Index`, excessive `Weekly_Working_Hours`, and severe `Sleep_Hours_Per_Night` deficits consistently degrade life satisfaction scores.
- **Logarithmic Income Effect**: Beyond a middle-income threshold ($6,000+/mo), additional monetary gains exhibit diminishing returns compared to relational and health gains.

### 2. Local Waterfall Explanations (Individual Profiles)
- **High Satisfaction Profile (Predicted: 8.47 / 10.0)**:
  - Boosters: Strong social support (+0.16 pts), high family quality (+0.16 pts), physical vitality (+0.12 pts).
- **Low Satisfaction Profile (Predicted: 4.19 / 10.0)**:
  - Detractors: Severe mental distress (-0.65 pts), social isolation (-0.25 pts), poor family ties (-0.22 pts).

---

## 📁 Repository Structure

```
Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI/
├── data/
│   ├── life_satisfaction_dataset.csv     # Multi-feature structured dataset (3000 rows)
│   └── data_dictionary.md                # Detailed variable documentation
├── notebooks/
│   └── 01_life_satisfaction_ml_xai_pipeline.ipynb  # Interactive Jupyter workflow
├── src/
│   ├── __init__.py                       # Package initializer
│   ├── data_loader.py                   # Data ingestion and splitting
│   ├── preprocess.py                    # TabularPreprocessor pipeline
│   ├── train_models.py                  # Model training and benchmark suite
│   ├── evaluate.py                      # Metrics and visualization generators
│   ├── xai_explainer.py                 # SHAP global & local interpretability
│   └── predict.py                       # Inference & attribution engine
├── models/
│   ├── best_regression_model.pkl        # Serialized top regression model
│   ├── best_classification_model.pkl    # Serialized top classification model
│   ├── shap_tree_model.pkl              # Fitted TreeExplainer model
│   └── preprocessor.pkl                 # Fitted transformer pipeline
├── reports/
│   ├── figures/                         # High-resolution generated charts
│   │   ├── 01_target_distribution.png
│   │   ├── 02_correlation_matrix.png
│   │   ├── 03_model_performance_comparison.png
│   │   ├── 04_actual_vs_predicted.png
│   │   ├── 05_confusion_matrix.png
│   │   ├── 06_shap_summary_beeswarm.png
│   │   ├── 07_shap_feature_importance_bar.png
│   │   ├── 08_shap_dependence_mental_health.png
│   │   ├── 09_shap_dependence_income.png
│   │   ├── 10_shap_waterfall_high_satisfaction.png
│   │   └── 11_shap_waterfall_low_satisfaction.png
│   └── metrics_summary.json             # Complete benchmark summary
├── scripts/
│   ├── generate_dataset.py              # Dataset synthesis utility
│   └── generate_notebook.py             # Notebook synthesis utility
├── app.py                               # Interactive prediction & XAI CLI tool
├── requirements.txt                     # Dependencies
├── .gitignore                           # Ignored files
└── README.md                            # Project documentation
```

---

## 💻 Installation & Quickstart

### 1. Clone the Repository
```bash
git clone https://github.com/Muntasir-Shawon/Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI.git
cd Life-Satisfaction-prediction-using-Machine-Learning-and-Explainable-AI
```

### 2. Set Up Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🎯 Usage Guide

### 1. Run the Full Training & Evaluation Pipeline
```bash
python src/train_models.py
```

### 2. Generate Explainable AI (SHAP) Reports
```bash
python src/xai_explainer.py
```

### 3. Run the Interactive Prediction Demo
```bash
# Automated demo across archetype profiles:
python app.py --demo

# Interactive profile tester:
python app.py
```

### 4. Use as a Python Module in Your Own Code
```python
from src.predict import LifeSatisfactionPredictor

predictor = LifeSatisfactionPredictor()

custom_profile = {
    'Age': 29,
    'Gender': 'Male',
    'Education_Level': 'Bachelor',
    'Urban_Rural': 'Urban',
    'Employment_Status': 'Employed Full-Time',
    'Monthly_Income_USD': 4500.0,
    'Financial_Stress_Index': 4.0,
    'Physical_Health_Score': 8.0,
    'Mental_Health_Index': 7.5,
    'Sleep_Hours_Per_Night': 7.0,
    'Healthcare_Access_Rating': 7.5,
    'Social_Support_Score': 7.8,
    'Family_Relationship_Quality': 8.0,
    'Community_Involvement_Score': 6.0,
    'Generosity_Index': 5.5,
    'Weekly_Working_Hours': 40.0,
    'Work_Life_Balance_Score': 7.0,
    'Job_Satisfaction_Score': 7.5,
    'Commute_Time_Minutes': 30.0,
    'Freedom_Life_Choices': 7.5,
    'Perception_of_Corruption': 4.0,
    'Trust_in_Institutions': 6.8,
    'Safety_Security_Index': 7.8,
    'Environmental_Quality_Score': 7.2,
    'Air_Quality_Index': 40.0
}

result = predictor.predict(custom_profile)
print(f"Predicted Score: {result['predicted_score']}/10.0")
print(f"Satisfaction Tier: {result['satisfaction_level']}")
```

---

## 👤 Author & Acknowledgements

- **Author**: [Muntasir Shawon](https://github.com/Muntasir-Shawon)
- **Methodology Inspired by**:
  - *OECD Better Life Index*
  - *United Nations Sustainable Development Solutions Network (World Happiness Report)*
  - *Lundberg & Lee (SHAP: A Unified Approach to Interpreting Model Predictions)*

---
*If you find this repository helpful, consider giving it a ⭐!*
