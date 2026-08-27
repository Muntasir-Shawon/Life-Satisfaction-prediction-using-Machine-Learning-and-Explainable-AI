"""
Interactive Life Satisfaction Prediction and XAI Demonstration App.
Evaluates national / population profiles using the real Kaggle World Happiness dataset models.
"""

import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import LifeSatisfactionPredictor

ARCHETYPES = {
    "1": {
        "name": "High Well-Being Nation (Western Europe / Nordic Profile)",
        "data": {
            'Regional_Indicator': 'Western Europe',
            'Year': 2024,
            'Log_GDP_per_Capita': 10.95,
            'Social_Support': 0.96,
            'Healthy_Life_Expectancy': 74.0,
            'Freedom_Life_Choices': 0.95,
            'Generosity': 0.16,
            'Perceptions_of_Corruption': 0.18,
            'Positive_Affect': 0.82,
            'Negative_Affect': 0.16
        }
    },
    "2": {
        "name": "Emerging Middle-Income Nation (Latin America Profile)",
        "data": {
            'Regional_Indicator': 'Latin America and Caribbean',
            'Year': 2024,
            'Log_GDP_per_Capita': 9.45,
            'Social_Support': 0.88,
            'Healthy_Life_Expectancy': 67.5,
            'Freedom_Life_Choices': 0.81,
            'Generosity': -0.05,
            'Perceptions_of_Corruption': 0.78,
            'Positive_Affect': 0.84,
            'Negative_Affect': 0.28
        }
    },
    "3": {
        "name": "Vulnerable / Low-Income Nation (Sub-Saharan Africa Profile)",
        "data": {
            'Regional_Indicator': 'Sub-Saharan Africa',
            'Year': 2024,
            'Log_GDP_per_Capita': 7.65,
            'Social_Support': 0.58,
            'Healthy_Life_Expectancy': 52.0,
            'Freedom_Life_Choices': 0.65,
            'Generosity': 0.02,
            'Perceptions_of_Corruption': 0.84,
            'Positive_Affect': 0.64,
            'Negative_Affect': 0.38
        }
    }
}

def display_prediction(predictor, profile_name, data):
    print(f"\n{'='*70}")
    print(f" PROFILE: {profile_name}")
    print(f"{'='*70}")
    
    result = predictor.predict(data)
    
    print(f"\n>> PREDICTED LIFE SATISFACTION SCORE : {result['predicted_score']} / 10.0")
    print(f">> PREDICTED SATISFACTION LEVEL     : {result['satisfaction_level']}")
    print(f">> POPULATION BASELINE (Expected)    : {result['base_value']} / 10.0")
    print(f"\n[+] Key Positive Drivers (Boosters):")
    for b in result['top_boosters']:
        print(f"    * {b['Feature']:<32} : +{b['SHAP_Impact']:.3f} pts")
        
    print(f"\n[-] Key Negative Drivers (Detractors):")
    for d in result['top_detractors']:
        print(f"    * {d['Feature']:<32} : {d['SHAP_Impact']:.3f} pts")
    print(f"{'='*70}\n")

def main():
    parser = argparse.ArgumentParser(description="Life Satisfaction ML & Explainable AI Prediction App")
    parser.add_argument("--demo", action="store_true", help="Run automated demonstration on all archetypes")
    args = parser.parse_args()
    
    print("\n-------------------------------------------------------------------")
    print("  Life Satisfaction Predictor & Explainable AI (XAI) CLI")
    print("  Trained on Real-Life Kaggle World Happiness & Life Ladder Dataset")
    print("-------------------------------------------------------------------")
    
    predictor = LifeSatisfactionPredictor()
    
    if args.demo:
        for key, archetype in ARCHETYPES.items():
            display_prediction(predictor, archetype['name'], archetype['data'])
        return
        
    print("\nSelect an option:")
    print(" 1) Evaluate 'High Well-Being Nation (Nordic Profile)'")
    print(" 2) Evaluate 'Emerging Middle-Income Nation (Latin America Profile)'")
    print(" 3) Evaluate 'Vulnerable / Low-Income Nation (Sub-Saharan Africa Profile)'")
    print(" 4) Run all demo profiles")
    print(" Q) Quit")
    
    choice = input("\nEnter choice [1-4 or Q]: ").strip().upper()
    
    if choice in ["1", "2", "3"]:
        display_prediction(predictor, ARCHETYPES[choice]['name'], ARCHETYPES[choice]['data'])
    elif choice == "4":
        for key, archetype in ARCHETYPES.items():
            display_prediction(predictor, archetype['name'], archetype['data'])
    else:
        print("Exiting...")

if __name__ == '__main__':
    main()
