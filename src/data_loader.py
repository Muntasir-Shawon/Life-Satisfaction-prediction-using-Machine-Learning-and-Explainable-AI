"""
Data loading and dataset splitting module.
"""

import os
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'data',
    'life_satisfaction_dataset.csv'
)

def load_dataset(filepath=None):
    """
    Loads life satisfaction dataset from CSV.
    """
    if filepath is None:
        filepath = DEFAULT_DATA_PATH
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")
        
    df = pd.read_csv(filepath)
    return df

def get_feature_target_split(df, task='regression'):
    """
    Splits DataFrame into features X and target y.
    task: 'regression' (Life_Satisfaction_Score) or 'classification' (Satisfaction_Level)
    """
    target_col = 'Life_Satisfaction_Score' if task == 'regression' else 'Satisfaction_Level'
    drop_cols = ['Country_Name', 'Life_Satisfaction_Score', 'Satisfaction_Level']
    
    X = df.drop(columns=[col for col in drop_cols if col in df.columns])
    y = df[target_col]
    
    return X, y

def split_data(X, y, test_size=0.2, random_state=42, stratify=None):
    """
    Splits features and targets into Train and Test subsets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify
    )
    return X_train, X_test, y_train, y_test

if __name__ == '__main__':
    df = load_dataset()
    print(f"Loaded dataset successfully. Shape: {df.shape}")
    X, y = get_feature_target_split(df, task='regression')
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
