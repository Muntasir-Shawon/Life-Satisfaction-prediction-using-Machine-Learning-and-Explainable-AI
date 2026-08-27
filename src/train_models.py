"""
Model training and experimentation module.
Trains and compares multiple regression and classification algorithms.
"""

import os
import json
import joblib
import pandas as pd
import numpy as np

from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier
)
from xgboost import XGBRegressor, XGBClassifier
from lightgbm import LGBMRegressor, LGBMClassifier
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV

from data_loader import load_dataset, get_feature_target_split, split_data
from preprocess import TabularPreprocessor
from evaluate import (
    evaluate_regression_model,
    evaluate_classification_model,
    plot_target_distribution,
    plot_correlation_heatmap,
    plot_model_comparison,
    plot_actual_vs_predicted,
    plot_confusion_matrix_chart
)

def get_regression_models():
    """
    Returns candidate regression models.
    """
    return {
        'Ridge Regression': Ridge(alpha=1.0, random_state=42),
        'Lasso Regression': Lasso(alpha=0.01, random_state=42),
        'Support Vector Regressor': SVR(C=1.5, epsilon=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
        'Extra Trees': ExtraTreesRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=150, learning_rate=0.06, max_depth=4, subsample=0.85, random_state=42, n_jobs=-1),
        'LightGBM': LGBMRegressor(n_estimators=150, learning_rate=0.06, max_depth=4, num_leaves=15, random_state=42, verbose=-1, n_jobs=-1)
    }

def get_classification_models():
    """
    Returns candidate classification models.
    """
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=150, learning_rate=0.08, max_depth=4, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=150, learning_rate=0.06, max_depth=4, random_state=42, n_jobs=-1),
        'LightGBM': LGBMClassifier(n_estimators=150, learning_rate=0.06, max_depth=4, num_leaves=15, random_state=42, verbose=-1, n_jobs=-1)
    }

def train_and_evaluate_all():
    """
    Executes full training pipeline across regression and classification tasks.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    figures_dir = os.path.join(base_dir, 'reports', 'figures')
    metrics_path = os.path.join(base_dir, 'reports', 'metrics_summary.json')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    # 1. Load Data
    print("[1/5] Loading Life Satisfaction Dataset...")
    df = load_dataset()
    
    # Generate EDA figures
    print("      Generating EDA Figures...")
    plot_target_distribution(df, os.path.join(figures_dir, '01_target_distribution.png'))
    plot_correlation_heatmap(df, os.path.join(figures_dir, '02_correlation_matrix.png'))
    
    # 2. Regression Pipeline
    print("[2/5] Running Regression Pipeline...")
    X_reg, y_reg = get_feature_target_split(df, task='regression')
    X_train_r, X_test_r, y_train_r, y_test_r = split_data(X_reg, y_reg, test_size=0.2, random_state=42)
    
    preprocessor = TabularPreprocessor()
    X_train_r_trans = preprocessor.fit_transform(X_train_r)
    X_test_r_trans = preprocessor.transform(X_test_r)
    
    # Save preprocessor
    prep_path = os.path.join(models_dir, 'preprocessor.pkl')
    preprocessor.save(prep_path)
    print(f"      Saved Preprocessor to {prep_path}")
    
    reg_models = get_regression_models()
    reg_results = []
    trained_reg_models = {}
    
    for name, model in reg_models.items():
        print(f"      Training Regression Model: {name}...")
        model.fit(X_train_r_trans, y_train_r)
        y_pred = model.predict(X_test_r_trans)
        metrics = evaluate_regression_model(y_test_r, y_pred, model_name=name)
        reg_results.append(metrics)
        trained_reg_models[name] = model
        print(f"        -> R2: {metrics['r2_score']:.4f} | RMSE: {metrics['rmse']:.4f} | MAE: {metrics['mae']:.4f}")
        
    reg_results_df = pd.DataFrame(reg_results)
    
    # Select Best Regression Model
    best_reg_name = reg_results_df.sort_values(by='r2_score', ascending=False).iloc[0]['model']
    best_reg_model = trained_reg_models[best_reg_name]
    best_reg_path = os.path.join(models_dir, 'best_regression_model.pkl')
    joblib.dump(best_reg_model, best_reg_path)
    print(f"      Best Regression Model: {best_reg_name} (Saved to {best_reg_path})")
    
    # Generate Regression plots
    plot_model_comparison(reg_results_df, os.path.join(figures_dir, '03_model_performance_comparison.png'))
    best_y_pred = best_reg_model.predict(X_test_r_trans)
    plot_actual_vs_predicted(y_test_r, best_y_pred, best_reg_name, os.path.join(figures_dir, '04_actual_vs_predicted.png'))
    
    # 3. Classification Pipeline
    print("[3/5] Running Classification Pipeline...")
    X_clf, y_clf = get_feature_target_split(df, task='classification')
    # Encode categorical target
    label_mapping = {'Low': 0, 'Medium': 1, 'High': 2}
    inv_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}
    y_clf_encoded = y_clf.map(label_mapping)
    
    X_train_c, X_test_c, y_train_c, y_test_c = split_data(
        X_clf, y_clf_encoded, test_size=0.2, random_state=42, stratify=y_clf_encoded
    )
    
    X_train_c_trans = preprocessor.transform(X_train_c)
    X_test_c_trans = preprocessor.transform(X_test_c)
    
    clf_models = get_classification_models()
    clf_results = []
    trained_clf_models = {}
    
    for name, model in clf_models.items():
        print(f"      Training Classifier: {name}...")
        model.fit(X_train_c_trans, y_train_c)
        y_pred_c = model.predict(X_test_c_trans)
        metrics = evaluate_classification_model(y_test_c, y_pred_c, model_name=name)
        clf_results.append(metrics)
        trained_clf_models[name] = model
        print(f"        -> Accuracy: {metrics['accuracy']:.4f} | Weighted F1: {metrics['f1_weighted']:.4f}")
        
    clf_results_df = pd.DataFrame(clf_results)
    
    # Select Best Classification Model
    best_clf_name = clf_results_df.sort_values(by='f1_weighted', ascending=False).iloc[0]['model']
    best_clf_model = trained_clf_models[best_clf_name]
    best_clf_path = os.path.join(models_dir, 'best_classification_model.pkl')
    joblib.dump(best_clf_model, best_clf_path)
    print(f"      Best Classifier: {best_clf_name} (Saved to {best_clf_path})")
    
    # Plot Confusion Matrix
    best_c_pred = best_clf_model.predict(X_test_c_trans)
    y_test_c_labels = [inv_mapping[i] for i in y_test_c]
    best_c_pred_labels = [inv_mapping[i] for i in best_c_pred]
    plot_confusion_matrix_chart(y_test_c_labels, best_c_pred_labels, ['Low', 'Medium', 'High'],
                               os.path.join(figures_dir, '05_confusion_matrix.png'))
    
    # 4. Save Metrics Summary
    print("[4/5] Saving Metrics Summary JSON...")
    summary = {
        'best_regression_model': best_reg_name,
        'best_classification_model': best_clf_name,
        'regression_benchmark': reg_results,
        'classification_benchmark': clf_results
    }
    with open(metrics_path, 'w') as f:
        json.dump(summary, f, indent=4)
    print(f"      Saved metrics summary to: {metrics_path}")
    
    print("[5/5] Training Pipeline Completed Successfully!")
    return best_reg_model, preprocessor, X_train_r_trans, X_test_r_trans, y_test_r

if __name__ == '__main__':
    train_and_evaluate_all()
