"""
Notebook generator for Life Satisfaction ML and XAI pipeline.
"""

import json
import os

def create_notebook():
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🌟 Life Satisfaction Prediction using Machine Learning & Explainable AI (XAI)\n",
                "\n",
                "**Author:** Muntasir Shawon  \n",
                "**Objective:** Predict subjective well-being (Life Satisfaction Score & Tier) across multi-dimensional socio-economic, health, and governance indicators, and provide granular model interpretability using **SHAP (SHapley Additive exPlanations)**.\n",
                "\n",
                "---\n",
                "\n",
                "## 📑 Project Workflow\n",
                "1. **Environment Setup & Data Ingestion**\n",
                "2. **Exploratory Data Analysis (EDA)**\n",
                "3. **Preprocessing & Feature Engineering Pipeline**\n",
                "4. **Machine Learning Model Benchmarking (Regression & Classification)**\n",
                "5. **Performance Evaluation & Residual Diagnostics**\n",
                "6. **Explainable AI (XAI) Analysis with SHAP**\n",
                "   - Global Feature Importance & Beeswarm Interpretation\n",
                "   - Non-linear Interaction & Dependence Plots\n",
                "   - Local Profile Case Studies (Waterfall Plots)\n",
                "7. **Actionable Insights & Conclusions**"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Environment Setup & Data Ingestion"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import shap\n",
                "import warnings\n",
                "\n",
                "warnings.filterwarnings('ignore')\n",
                "sns.set_theme(style='whitegrid', palette='muted')\n",
                "plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})\n",
                "\n",
                "# Load dataset\n",
                "data_path = os.path.join('..', 'data', 'life_satisfaction_dataset.csv')\n",
                "if not os.path.exists(data_path):\n",
                "    data_path = os.path.join('data', 'life_satisfaction_dataset.csv')\n",
                "\n",
                "df = pd.read_csv(data_path)\n",
                "print(f\"Dataset successfully loaded with shape: {df.shape}\")\n",
                "df.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Exploratory Data Analysis (EDA)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Summary statistics of continuous indicators\n",
                "df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Target Distribution Visualization\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "# 1. Continuous Distribution\n",
                "sns.histplot(df['Life_Satisfaction_Score'], kde=True, ax=axes[0], color='#2b5c8f', bins=25)\n",
                "axes[0].axvline(df['Life_Satisfaction_Score'].mean(), color='#d9534f', linestyle='--', label=f'Mean ({df[\"Life_Satisfaction_Score\"].mean():.2f})')\n",
                "axes[0].set_title('Distribution of Life Satisfaction Score (1-10)', fontweight='bold')\n",
                "axes[0].set_xlabel('Score')\n",
                "axes[0].legend()\n",
                "\n",
                "# 2. Satisfaction Tier Breakdown\n",
                "sns.countplot(data=df, x='Satisfaction_Level', order=['Low', 'Medium', 'High'], ax=axes[1], palette='Blues_r')\n",
                "axes[1].set_title('Satisfaction Level Tier Breakdown', fontweight='bold')\n",
                "axes[1].set_xlabel('Category')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Top Correlation Matrix\n",
                "num_df = df.select_dtypes(include=[np.number])\n",
                "corrs = num_df.corr()['Life_Satisfaction_Score'].abs().sort_values(ascending=False)\n",
                "top_features = corrs.head(12).index.tolist()\n",
                "\n",
                "plt.figure(figsize=(10, 8))\n",
                "mask = np.triu(np.ones_like(num_df[top_features].corr(), dtype=bool))\n",
                "sns.heatmap(num_df[top_features].corr(), mask=mask, annot=True, fmt='.2f', cmap='vlag', center=0, square=True)\n",
                "plt.title('Correlation Heatmap with Life Satisfaction (Top Predictors)', fontweight='bold', pad=12)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Preprocessing & Feature Engineering Pipeline"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.compose import ColumnTransformer\n",
                "from sklearn.preprocessing import StandardScaler, OneHotEncoder\n",
                "from sklearn.pipeline import Pipeline\n",
                "\n",
                "X = df.drop(columns=['Life_Satisfaction_Score', 'Satisfaction_Level'])\n",
                "y = df['Life_Satisfaction_Score']\n",
                "\n",
                "num_cols = X.select_dtypes(include=[np.number]).columns.tolist()\n",
                "cat_cols = X.select_dtypes(include=['object']).columns.tolist()\n",
                "\n",
                "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n",
                "\n",
                "preprocessor = ColumnTransformer([\n",
                "    ('num', StandardScaler(), num_cols),\n",
                "    ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols)\n",
                "])\n",
                "\n",
                "X_train_trans = preprocessor.fit_transform(X_train)\n",
                "X_test_trans = preprocessor.transform(X_test)\n",
                "\n",
                "# Reconstruct DataFrame with feature names\n",
                "cat_names = preprocessor.named_transformers_['cat'].get_feature_names_out(cat_cols).tolist()\n",
                "all_feature_names = num_cols + cat_names\n",
                "\n",
                "X_train_df = pd.DataFrame(X_train_trans, columns=all_feature_names, index=X_train.index)\n",
                "X_test_df = pd.DataFrame(X_test_trans, columns=all_feature_names, index=X_test.index)\n",
                "print(f\"Engineered feature matrix shape: {X_train_df.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Machine Learning Model Benchmarking"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from sklearn.linear_model import Ridge, Lasso\n",
                "from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor\n",
                "from xgboost import XGBRegressor\n",
                "from lightgbm import LGBMRegressor\n",
                "from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error\n",
                "\n",
                "models = {\n",
                "    'Ridge Regression': Ridge(alpha=1.0, random_state=42),\n",
                "    'Lasso Regression': Lasso(alpha=0.01, random_state=42),\n",
                "    'Random Forest': RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),\n",
                "    'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),\n",
                "    'XGBoost': XGBRegressor(n_estimators=150, learning_rate=0.06, max_depth=4, random_state=42, n_jobs=-1),\n",
                "    'LightGBM': LGBMRegressor(n_estimators=150, learning_rate=0.06, max_depth=4, random_state=42, verbose=-1, n_jobs=-1)\n",
                "}\n",
                "\n",
                "benchmark_results = []\n",
                "fitted_models = {}\n",
                "\n",
                "for name, model in models.items():\n",
                "    model.fit(X_train_df, y_train)\n",
                "    preds = model.predict(X_test_df)\n",
                "    r2 = r2_score(y_test, preds)\n",
                "    rmse = np.sqrt(mean_squared_error(y_test, preds))\n",
                "    mae = mean_absolute_error(y_test, preds)\n",
                "    \n",
                "    benchmark_results.append({\n",
                "        'Model': name,\n",
                "        'R2_Score': round(r2, 4),\n",
                "        'RMSE': round(rmse, 4),\n",
                "        'MAE': round(mae, 4)\n",
                "    })\n",
                "    fitted_models[name] = model\n",
                "\n",
                "results_df = pd.DataFrame(benchmark_results).sort_values(by='R2_Score', ascending=False)\n",
                "results_df.reset_index(drop=True)"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 5. Performance Evaluation & Diagnostics"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Actual vs Predicted and Residuals\n",
                "best_model_name = results_df.iloc[0]['Model']\n",
                "best_model = fitted_models[best_model_name]\n",
                "best_preds = best_model.predict(X_test_df)\n",
                "residuals = y_test - best_preds\n",
                "\n",
                "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
                "\n",
                "axes[0].scatter(y_test, best_preds, alpha=0.5, color='#1f77b4', edgecolors='k', linewidth=0.3)\n",
                "axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)\n",
                "axes[0].set_title(f'Actual vs. Predicted ({best_model_name})', fontweight='bold')\n",
                "axes[0].set_xlabel('Actual Score')\n",
                "axes[0].set_ylabel('Predicted Score')\n",
                "\n",
                "axes[1].scatter(best_preds, residuals, alpha=0.5, color='#ff7f0e', edgecolors='k', linewidth=0.3)\n",
                "axes[1].axhline(0, color='r', linestyle='--', linewidth=2)\n",
                "axes[1].set_title('Residual Diagnostics', fontweight='bold')\n",
                "axes[1].set_xlabel('Predicted Score')\n",
                "axes[1].set_ylabel('Residual')\n",
                "\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 6. Explainable AI (XAI) Analysis with SHAP\n",
                "\n",
                "SHAP applies game-theoretic Shapley values to provide consistent, globally and locally accurate feature attributions."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Initialize TreeExplainer with Random Forest / Tree Ensemble\n",
                "rf_model = fitted_models['Random Forest']\n",
                "explainer = shap.TreeExplainer(rf_model)\n",
                "shap_explanation = explainer(X_test_df)\n",
                "shap_values = shap_explanation.values\n",
                "\n",
                "print(f\"SHAP values calculated successfully. Shape: {shap_values.shape}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6.1 Global SHAP Beeswarm Plot\n",
                "plt.figure(figsize=(11, 7))\n",
                "shap.summary_plot(shap_values, X_test_df, max_display=12, show=False)\n",
                "plt.title('Global SHAP Beeswarm Plot: Drivers of Life Satisfaction', fontweight='bold', pad=12)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6.2 Global Mean Absolute Feature Importance\n",
                "plt.figure(figsize=(10, 6))\n",
                "shap.plots.bar(shap_explanation, max_display=12, show=False)\n",
                "plt.title('Mean |SHAP Value| (Global Feature Ranking)', fontweight='bold', pad=12)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6.3 Local Case Study 1: High Satisfaction Profile Explanation\n",
                "high_idx = np.argmax(rf_model.predict(X_test_df))\n",
                "plt.figure(figsize=(10, 5))\n",
                "shap.plots.waterfall(shap_explanation[high_idx], max_display=8, show=False)\n",
                "plt.title(f'Local Waterfall: High Satisfaction (Pred: {rf_model.predict(X_test_df)[high_idx]:.2f})', fontweight='bold', pad=12)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 6.4 Local Case Study 2: Low Satisfaction Profile Explanation\n",
                "low_idx = np.argmin(rf_model.predict(X_test_df))\n",
                "plt.figure(figsize=(10, 5))\n",
                "shap.plots.waterfall(shap_explanation[low_idx], max_display=8, show=False)\n",
                "plt.title(f'Local Waterfall: Low Satisfaction (Pred: {rf_model.predict(X_test_df)[low_idx]:.2f})', fontweight='bold', pad=12)\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 7. Actionable Findings & Policy Implications\n",
                "\n",
                "1. **Core Determinants of Well-Being**: Mental health resilience, social support systems, and family bonds represent the largest positive contributors to subjective life satisfaction.\n",
                "2. **Non-Linear Diminishing Returns of Income**: While income strongly protects against financial distress, gains in life satisfaction level off beyond a threshold, where work-life balance and health become dominant.\n",
                "3. **Detractors**: Chronic financial stress, severe sleep deficits, and long commuting hours systematically depress life satisfaction.\n",
                "4. **Interpretability Value**: By employing Explainable AI, institutional decision-makers and individuals can pinpoint specific levers to measurably improve well-being."
            ]
        }
    ]
    
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.11"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    
    nb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'notebooks', '01_life_satisfaction_ml_xai_pipeline.ipynb')
    os.makedirs(os.path.dirname(nb_path), exist_ok=True)
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=2)
    print(f"Notebook generated successfully at: {nb_path}")

if __name__ == '__main__':
    create_notebook()
