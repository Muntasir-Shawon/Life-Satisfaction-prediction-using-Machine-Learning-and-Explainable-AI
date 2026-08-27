"""
Exports model weights, scalers, regional stats, and SHAP baselines for client-side JavaScript inference.
"""

import sys
import os
import json
import numpy as np
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from preprocess import TabularPreprocessor
import joblib

def export_model_for_web():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    data_dir = os.path.join(base_dir, 'data')
    
    df = pd.read_csv(os.path.join(data_dir, 'life_satisfaction_dataset.csv'))
    prep = TabularPreprocessor.load(os.path.join(models_dir, 'preprocessor.pkl'))
    best_model = joblib.load(os.path.join(models_dir, 'best_regression_model.pkl'))
    
    # Feature transformation
    X = df.drop(columns=['Country_Name', 'Life_Satisfaction_Score', 'Satisfaction_Level'])
    y = df['Life_Satisfaction_Score']
    X_trans = prep.transform(X)
    
    # Extract scaler
    scaler = prep.preprocessor.named_transformers_['num'].named_steps['scaler']
    num_means = {col: float(val) for col, val in zip(prep.num_cols, scaler.mean_)}
    num_stds = {col: float(val) for col, val in zip(prep.num_cols, scaler.scale_)}
    
    # Train Ridge surrogate for exact linear SHAP attributions in browser
    from sklearn.linear_model import Ridge
    surrogate = Ridge(alpha=1.0)
    surrogate.fit(X_trans, y)
    
    # Regional summary statistics
    regional_stats = {}
    for region, group in df.groupby('Regional_Indicator'):
        regional_stats[region] = {
            'avg_score': round(float(group['Life_Satisfaction_Score'].mean()), 2),
            'avg_gdp': round(float(group['Log_GDP_per_Capita'].mean()), 2),
            'avg_social': round(float(group['Social_Support'].mean()), 2),
            'avg_health': round(float(group['Healthy_Life_Expectancy'].mean()), 1),
            'avg_freedom': round(float(group['Freedom_Life_Choices'].mean()), 2),
            'avg_corruption': round(float(group['Perceptions_of_Corruption'].mean()), 2),
            'avg_positive': round(float(group['Positive_Affect'].mean()), 2),
            'avg_negative': round(float(group['Negative_Affect'].mean()), 2),
            'count': int(len(group))
        }
        
    web_config = {
        'baseline_score': round(float(y.mean()), 3),
        'intercept': round(float(surrogate.intercept_), 4),
        'feature_names': prep.feature_names,
        'num_cols': prep.num_cols,
        'cat_cols': prep.cat_cols,
        'num_means': num_means,
        'num_stds': num_stds,
        'coefficients': {name: round(float(coef), 4) for name, coef in zip(prep.feature_names, surrogate.coef_)},
        'regional_stats': regional_stats,
        'global_min_score': 2.38,
        'global_max_score': 8.02
    }
    
    output_path = os.path.join(base_dir, 'models', 'web_model_config.json')
    with open(output_path, 'w') as f:
        json.dump(web_config, f, indent=2)
    print(f"Exported web model config to: {output_path}")
    return web_config

if __name__ == '__main__':
    export_model_for_web()
