"""
Explainable AI (XAI) module using SHAP (SHapley Additive exPlanations).
Generates global and local interpretability visualizations for Life Satisfaction predictions.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from data_loader import load_dataset, get_feature_target_split, split_data
from preprocess import TabularPreprocessor

# Set clean default font
plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 11})

def generate_xai_reports():
    """
    Computes SHAP values and outputs full suite of XAI interpretability plots.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    figures_dir = os.path.join(base_dir, 'reports', 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    print("[1/4] Loading Data and Models for Explainability Analysis...")
    df = load_dataset()
    X, y = get_feature_target_split(df, task='regression')
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
    
    prep_path = os.path.join(models_dir, 'preprocessor.pkl')
    preprocessor = TabularPreprocessor.load(prep_path)
    
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    # Train or load a dedicated tree-based model for TreeExplainer
    from sklearn.ensemble import RandomForestRegressor
    print("      Training Optimized Random Forest Regressor for TreeExplainer...")
    explainer_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=10,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    )
    explainer_model.fit(X_train_trans, y_train)
    
    # Save the explainer model
    joblib.dump(explainer_model, os.path.join(models_dir, 'shap_tree_model.pkl'))
    
    # 2. Compute SHAP Values
    print("[2/4] Computing SHAP Values using TreeExplainer...")
    explainer = shap.TreeExplainer(explainer_model)
    shap_explanation = explainer(X_test_trans)
    shap_values = shap_explanation.values
    
    # 3. Global Interpretability Visualizations
    print("[3/4] Generating Global Interpretability Visualizations...")
    
    # 3.1 SHAP Beeswarm Summary Plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test_trans, show=False, max_display=15)
    plt.title("SHAP Summary Plot: Feature Impact on Life Satisfaction Score", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    beeswarm_path = os.path.join(figures_dir, '06_shap_summary_beeswarm.png')
    plt.savefig(beeswarm_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"      Saved Beeswarm Plot: {beeswarm_path}")
    
    # 3.2 SHAP Global Feature Importance Bar Plot
    plt.figure(figsize=(10, 7))
    shap.plots.bar(shap_explanation, max_display=15, show=False)
    plt.title("Global Feature Importance (Mean |SHAP Value|)", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    bar_path = os.path.join(figures_dir, '07_shap_feature_importance_bar.png')
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"      Saved Bar Plot: {bar_path}")
    
    # 3.3 SHAP Dependence Plot: Log GDP per capita & Social Support
    plt.figure(figsize=(10, 6))
    if 'Log_GDP_per_Capita' in X_test_trans.columns and 'Social_Support' in X_test_trans.columns:
        shap.dependence_plot(
            'Log_GDP_per_Capita',
            shap_values,
            X_test_trans,
            interaction_index='Social_Support',
            show=False
        )
        plt.title("SHAP Dependence: Log GDP per capita vs. SHAP Value (Colored by Social Support)",
                  fontsize=12, fontweight='bold', pad=12)
        plt.tight_layout()
        dep_path1 = os.path.join(figures_dir, '08_shap_dependence_gdp_social.png')
        plt.savefig(dep_path1, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"      Saved Dependence Plot 1: {dep_path1}")

    # 3.4 SHAP Dependence Plot: Healthy Life Expectancy & Freedom
    plt.figure(figsize=(10, 6))
    if 'Healthy_Life_Expectancy' in X_test_trans.columns and 'Freedom_Life_Choices' in X_test_trans.columns:
        shap.dependence_plot(
            'Healthy_Life_Expectancy',
            shap_values,
            X_test_trans,
            interaction_index='Freedom_Life_Choices',
            show=False
        )
        plt.title("SHAP Dependence: Healthy Life Expectancy vs. SHAP Value (Colored by Freedom)",
                  fontsize=12, fontweight='bold', pad=12)
        plt.tight_layout()
        dep_path2 = os.path.join(figures_dir, '09_shap_dependence_health_freedom.png')
        plt.savefig(dep_path2, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"      Saved Dependence Plot 2: {dep_path2}")

    # 4. Local Interpretability (Case Studies)
    print("[4/4] Generating Local Case Study Waterfall Visualizations...")
    
    # Find sample with highest predicted satisfaction
    preds = explainer_model.predict(X_test_trans)
    high_idx = np.argmax(preds)
    low_idx = np.argmin(preds)
    
    # High Satisfaction Waterfall
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_explanation[high_idx], max_display=10, show=False)
    plt.title(f"Case Study 1: Local SHAP Explanation for High Life Satisfaction (Pred: {preds[high_idx]:.2f}/10)",
              fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    wf_high_path = os.path.join(figures_dir, '10_shap_waterfall_high_satisfaction.png')
    plt.savefig(wf_high_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"      Saved High Satisfaction Waterfall: {wf_high_path}")
    
    # Low Satisfaction Waterfall
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_explanation[low_idx], max_display=10, show=False)
    plt.title(f"Case Study 2: Local SHAP Explanation for Low Life Satisfaction (Pred: {preds[low_idx]:.2f}/10)",
              fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    wf_low_path = os.path.join(figures_dir, '11_shap_waterfall_low_satisfaction.png')
    plt.savefig(wf_low_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"      Saved Low Satisfaction Waterfall: {wf_low_path}")
    
    print("\nExplainable AI (XAI) Analysis Completed Successfully!")

if __name__ == '__main__':
    generate_xai_reports()
