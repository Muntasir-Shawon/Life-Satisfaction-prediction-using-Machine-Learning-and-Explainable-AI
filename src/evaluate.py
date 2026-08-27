"""
Model evaluation, metrics computation, and visualization module.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    mean_absolute_error,
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
from scipy.stats import pearsonr

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({'font.sans-serif': 'Helvetica', 'font.size': 11, 'figure.autolayout': True})

def evaluate_regression_model(y_true, y_pred, model_name="Model"):
    """
    Computes standard regression metrics.
    """
    r2 = float(r2_score(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    corr, _ = pearsonr(y_true, y_pred)
    
    metrics = {
        'model': model_name,
        'r2_score': round(r2, 4),
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'pearson_r': round(float(corr), 4)
    }
    return metrics

def evaluate_classification_model(y_true, y_pred, model_name="Classifier"):
    """
    Computes standard classification metrics.
    """
    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    metrics = {
        'model': model_name,
        'accuracy': round(acc, 4),
        'precision_weighted': round(float(prec), 4),
        'recall_weighted': round(float(rec), 4),
        'f1_weighted': round(float(f1), 4)
    }
    return metrics

def plot_target_distribution(df, output_path):
    """
    Plots the target variable distributions (Continuous score & Categorical level).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Continuous Distribution
    sns.histplot(df['Life_Satisfaction_Score'], kde=True, ax=axes[0], color='#2b5c8f', bins=25)
    mean_val = df['Life_Satisfaction_Score'].mean()
    median_val = df['Life_Satisfaction_Score'].median()
    axes[0].axvline(mean_val, color='#d9534f', linestyle='--', linewidth=2, label=f'Mean ({mean_val:.2f})')
    axes[0].axvline(median_val, color='#5cb85c', linestyle=':', linewidth=2, label=f'Median ({median_val:.2f})')
    axes[0].set_title('Distribution of Life Satisfaction Score (1-10)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Life Satisfaction Score')
    axes[0].set_ylabel('Frequency')
    axes[0].legend()
    
    # 2. Categorical Count
    order = ['Low', 'Medium', 'High']
    sns.countplot(data=df, x='Satisfaction_Level', order=order, ax=axes[1], palette='Blues_r')
    for p in axes[1].patches:
        height = p.get_height()
        axes[1].annotate(f'{height} ({height/len(df)*100:.1f}%)',
                         (p.get_x() + p.get_width() / 2., height + 15),
                         ha='center', va='bottom', fontsize=11, fontweight='semibold')
    axes[1].set_title('Satisfaction Level Categories', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Satisfaction Level')
    axes[1].set_ylabel('Count')
    axes[1].set_ylim(0, max(df['Satisfaction_Level'].value_counts()) * 1.15)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")

def plot_correlation_heatmap(df, output_path, top_n=15):
    """
    Plots correlation matrix between top numeric predictors and Life Satisfaction.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    num_df = df.select_dtypes(include=[np.number])
    corrs = num_df.corr()['Life_Satisfaction_Score'].abs().sort_values(ascending=False)
    top_cols = corrs.head(top_n).index.tolist()
    
    corr_sub = num_df[top_cols].corr()
    
    plt.figure(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_sub, dtype=bool))
    sns.heatmap(corr_sub, mask=mask, annot=True, fmt='.2f', cmap='vlag',
                center=0, square=True, linewidths=0.5, cbar_kws={'shrink': 0.8})
    plt.title(f'Feature Correlation Heatmap with Life Satisfaction (Top {top_n} Features)',
              fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")

def plot_model_comparison(results_df, output_path):
    """
    Plots horizontal bar charts comparing R2 and RMSE across regression models.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results_sorted = results_df.sort_values(by='r2_score', ascending=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # R2 Score
    colors_r2 = sns.color_palette("mako", len(results_sorted))
    axes[0].barh(results_sorted['model'], results_sorted['r2_score'], color=colors_r2)
    axes[0].set_title('Model Comparison - $R^2$ Score (Higher is Better)', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('$R^2$ Score')
    axes[0].set_xlim(0, 1.0)
    for i, v in enumerate(results_sorted['r2_score']):
        axes[0].text(v + 0.02, i, f"{v:.4f}", va='center', fontweight='semibold')
        
    # RMSE
    results_rmse = results_df.sort_values(by='rmse', ascending=False)
    colors_rmse = sns.color_palette("rocket", len(results_rmse))
    axes[1].barh(results_rmse['model'], results_rmse['rmse'], color=colors_rmse)
    axes[1].set_title('Model Comparison - RMSE (Lower is Better)', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Root Mean Squared Error (RMSE)')
    for i, v in enumerate(results_rmse['rmse']):
        axes[1].text(v + 0.01, i, f"{v:.4f}", va='center', fontweight='semibold')
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")

def plot_actual_vs_predicted(y_true, y_pred, model_name, output_path):
    """
    Plots Actual vs. Predicted scatter plot and residuals.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Actual vs Predicted
    axes[0].scatter(y_true, y_pred, alpha=0.5, color='#1f77b4', edgecolors='k', linewidth=0.3)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction (y=x)')
    axes[0].set_title(f'Actual vs. Predicted Life Satisfaction ({model_name})', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Actual Life Satisfaction Score')
    axes[0].set_ylabel('Predicted Life Satisfaction Score')
    axes[0].legend()
    
    # 2. Residuals Plot
    axes[1].scatter(y_pred, residuals, alpha=0.5, color='#ff7f0e', edgecolors='k', linewidth=0.3)
    axes[1].axhline(0, color='r', linestyle='--', linewidth=2)
    axes[1].set_title(f'Residual Analysis ({model_name})', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Predicted Score')
    axes[1].set_ylabel('Residual (Actual - Predicted)')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")

def plot_confusion_matrix_chart(y_true, y_pred, labels, output_path):
    """
    Plots normalized confusion matrix heatmap.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize='true')
    
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=labels, yticklabels=labels, cbar=True)
    plt.title('Normalized Confusion Matrix (Satisfaction Level)', fontsize=13, fontweight='bold', pad=12)
    plt.xlabel('Predicted Label', fontweight='semibold')
    plt.ylabel('True Label', fontweight='semibold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved: {output_path}")
