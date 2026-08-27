"""
Inference and Local Explanation module.
Accepts country / population profile inputs, outputs predicted Life Satisfaction score/tier,
and provides instantaneous SHAP-based feature attribution (boosters vs detractors).
"""

import os
import joblib
import pandas as pd
import numpy as np
import shap

from preprocess import TabularPreprocessor

class LifeSatisfactionPredictor:
    """
    End-to-End Predictor and Local Explainer for Subjective Well-Being on Real-World Data.
    """
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
            
        prep_path = os.path.join(models_dir, 'preprocessor.pkl')
        reg_path = os.path.join(models_dir, 'best_regression_model.pkl')
        clf_path = os.path.join(models_dir, 'best_classification_model.pkl')
        shap_path = os.path.join(models_dir, 'shap_tree_model.pkl')
        
        self.preprocessor = TabularPreprocessor.load(prep_path)
        self.reg_model = joblib.load(reg_path)
        self.clf_model = joblib.load(clf_path) if os.path.exists(clf_path) else None
        
        # Load or initialize TreeExplainer
        tree_model = joblib.load(shap_path) if os.path.exists(shap_path) else self.reg_model
        self.explainer = shap.TreeExplainer(tree_model)
        self.inv_class_mapping = {0: 'Low', 1: 'Medium', 2: 'High'}

    def predict(self, input_data):
        """
        Accepts dict or pd.DataFrame of features.
        Returns prediction dictionary with score, category, and top contributing factors.
        """
        if isinstance(input_data, dict):
            df_input = pd.DataFrame([input_data])
        else:
            df_input = input_data.copy()
            
        X_trans = self.preprocessor.transform(df_input)
        
        # 1. Continuous Regression Prediction
        score = float(self.reg_model.predict(X_trans)[0])
        score = round(np.clip(score, 1.0, 10.0), 2)
        
        # 2. Classification Prediction
        if self.clf_model is not None:
            clf_pred = self.clf_model.predict(X_trans)[0]
            category = self.inv_class_mapping.get(clf_pred, str(clf_pred))
        else:
            category = 'High' if score > 6.20 else ('Low' if score < 4.80 else 'Medium')
            
        # 3. Local SHAP Attribution
        shap_vals = self.explainer(X_trans)
        feature_contributions = pd.DataFrame({
            'Feature': X_trans.columns,
            'SHAP_Impact': shap_vals.values[0]
        }).sort_values(by='SHAP_Impact', ascending=False)
        
        boosters = feature_contributions[feature_contributions['SHAP_Impact'] > 0].head(4).to_dict('records')
        detractors = feature_contributions[feature_contributions['SHAP_Impact'] < 0].tail(4).iloc[::-1].to_dict('records')
        
        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (np.ndarray, list)):
            expected_val = float(expected_val[0])
        else:
            expected_val = float(expected_val)
            
        return {
            'predicted_score': score,
            'satisfaction_level': category,
            'base_value': round(expected_val, 2),
            'top_boosters': boosters,
            'top_detractors': detractors
        }

if __name__ == '__main__':
    # Sample Test Profile (High Social Support & Economic Stability)
    sample_profile = {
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
    
    print("\nEvaluating Real-World Profile Profile...")
    predictor = LifeSatisfactionPredictor()
    result = predictor.predict(sample_profile)
    
    print(f"\n==========================================")
    print(f"Predicted Life Satisfaction Score : {result['predicted_score']} / 10.0")
    print(f"Predicted Satisfaction Tier       : {result['satisfaction_level']}")
    print(f"Model Baseline (Expected Value)   : {result['base_value']}")
    print(f"==========================================")
    
    print("\n[+] Top Positive Influencers (Boosters):")
    for item in result['top_boosters']:
        print(f"  * {item['Feature']}: +{item['SHAP_Impact']:.3f}")
        
    print("\n[-] Top Negative Influencers (Detractors):")
    for item in result['top_detractors']:
        print(f"  * {item['Feature']}: {item['SHAP_Impact']:.3f}")
    print("==========================================\n")
