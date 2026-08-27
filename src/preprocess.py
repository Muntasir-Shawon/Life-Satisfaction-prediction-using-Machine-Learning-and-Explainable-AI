"""
Data preprocessing and feature transformation pipeline.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
import joblib

from sklearn.impute import SimpleImputer

def identify_column_types(X):
    """
    Identifies numerical and categorical columns from DataFrame X.
    Excludes high-cardinality country names from one-hot encoding if present.
    """
    cat_cols = [c for c in X.select_dtypes(include=['object', 'category']).columns if c != 'Country_Name']
    num_cols = X.select_dtypes(include=['int64', 'float64', 'int32', 'float32']).columns.tolist()
    return num_cols, cat_cols

def build_preprocessor(num_cols, cat_cols):
    """
    Builds a ColumnTransformer pipeline with SimpleImputer, StandardScaler and OneHotEncoder.
    """
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('cat', cat_pipeline, cat_cols)
        ],
        remainder='drop'
    )
    return preprocessor

class TabularPreprocessor:
    """
    Wrapper class to manage fitting, transforming, and recovering feature names.
    """
    def __init__(self):
        self.preprocessor = None
        self.num_cols = []
        self.cat_cols = []
        self.feature_names = []
        
    def fit(self, X):
        self.num_cols, self.cat_cols = identify_column_types(X)
        self.preprocessor = build_preprocessor(self.num_cols, self.cat_cols)
        self.preprocessor.fit(X)
        self.feature_names = self._extract_feature_names()
        return self
        
    def transform(self, X):
        transformed = self.preprocessor.transform(X)
        return pd.DataFrame(transformed, columns=self.feature_names, index=X.index)
        
    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
        
    def _extract_feature_names(self):
        num_names = self.num_cols
        cat_encoder = self.preprocessor.named_transformers_['cat'].named_steps['onehot']
        cat_names = cat_encoder.get_feature_names_out(self.cat_cols).tolist()
        return num_names + cat_names

    def save(self, filepath):
        joblib.dump(self, filepath)
        
    @classmethod
    def load(cls, filepath):
        return joblib.load(filepath)

if __name__ == '__main__':
    from data_loader import load_dataset, get_feature_target_split, split_data
    df = load_dataset()
    X, y = get_feature_target_split(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    prep = TabularPreprocessor()
    X_train_trans = prep.fit_transform(X_train)
    X_test_trans = prep.transform(X_test)
    print(f"Transformed X_train shape: {X_train_trans.shape}")
    print(f"Features: {prep.feature_names[:10]} ...")
