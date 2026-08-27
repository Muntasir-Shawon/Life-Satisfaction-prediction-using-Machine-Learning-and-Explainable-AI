"""
Interactive Life Satisfaction Prediction and XAI Demonstration App.
Run in interactive CLI mode or evaluate pre-configured archetype profiles.
"""

import sys
import os
import argparse

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from predict import LifeSatisfactionPredictor

ARCHETYPES = {
    "1": {
        "name": "Well-Balanced Professional (Urban, High Health, Strong Support)",
        "data": {
            'Age': 34,
            'Gender': 'Female',
            'Education_Level': 'Master',
            'Urban_Rural': 'Urban',
            'Employment_Status': 'Employed Full-Time',
            'Monthly_Income_USD': 7800.0,
            'Financial_Stress_Index': 2.1,
            'Physical_Health_Score': 8.8,
            'Mental_Health_Index': 8.9,
            'Sleep_Hours_Per_Night': 7.8,
            'Healthcare_Access_Rating': 9.0,
            'Social_Support_Score': 8.7,
            'Family_Relationship_Quality': 9.1,
            'Community_Involvement_Score': 7.0,
            'Generosity_Index': 7.5,
            'Weekly_Working_Hours': 38.0,
            'Work_Life_Balance_Score': 8.5,
            'Job_Satisfaction_Score': 8.7,
            'Commute_Time_Minutes': 20.0,
            'Freedom_Life_Choices': 8.8,
            'Perception_of_Corruption': 2.5,
            'Trust_in_Institutions': 8.2,
            'Safety_Security_Index': 8.9,
            'Environmental_Quality_Score': 8.0,
            'Air_Quality_Index': 30.0
        }
    },
    "2": {
        "name": "High-Stress Overworked Worker (Long Hours, Low Support, Sleep Deprived)",
        "data": {
            'Age': 42,
            'Gender': 'Male',
            'Education_Level': 'Bachelor',
            'Urban_Rural': 'Urban',
            'Employment_Status': 'Employed Full-Time',
            'Monthly_Income_USD': 3900.0,
            'Financial_Stress_Index': 8.2,
            'Physical_Health_Score': 5.2,
            'Mental_Health_Index': 4.1,
            'Sleep_Hours_Per_Night': 5.2,
            'Healthcare_Access_Rating': 5.5,
            'Social_Support_Score': 4.3,
            'Family_Relationship_Quality': 4.8,
            'Community_Involvement_Score': 3.0,
            'Generosity_Index': 3.5,
            'Weekly_Working_Hours': 58.0,
            'Work_Life_Balance_Score': 3.2,
            'Job_Satisfaction_Score': 4.0,
            'Commute_Time_Minutes': 75.0,
            'Freedom_Life_Choices': 4.5,
            'Perception_of_Corruption': 6.8,
            'Trust_in_Institutions': 4.0,
            'Safety_Security_Index': 5.5,
            'Environmental_Quality_Score': 4.8,
            'Air_Quality_Index': 88.0
        }
    },
    "3": {
        "name": "Peaceful Retiree in Nature (Rural, High Community, Zero Work Stress)",
        "data": {
            'Age': 68,
            'Gender': 'Female',
            'Education_Level': 'Vocational',
            'Urban_Rural': 'Rural',
            'Employment_Status': 'Retired',
            'Monthly_Income_USD': 3200.0,
            'Financial_Stress_Index': 3.0,
            'Physical_Health_Score': 6.8,
            'Mental_Health_Index': 8.5,
            'Sleep_Hours_Per_Night': 8.0,
            'Healthcare_Access_Rating': 7.2,
            'Social_Support_Score': 8.9,
            'Family_Relationship_Quality': 9.4,
            'Community_Involvement_Score': 8.5,
            'Generosity_Index': 8.0,
            'Weekly_Working_Hours': 0.0,
            'Work_Life_Balance_Score': 9.2,
            'Job_Satisfaction_Score': 8.0,
            'Commute_Time_Minutes': 0.0,
            'Freedom_Life_Choices': 8.2,
            'Perception_of_Corruption': 3.8,
            'Trust_in_Institutions': 7.5,
            'Safety_Security_Index': 9.0,
            'Environmental_Quality_Score': 9.2,
            'Air_Quality_Index': 18.0
        }
    }
}

def display_prediction(predictor, profile_name, data):
    print(f"\n{'='*65}")
    print(f" PROFILE: {profile_name}")
    print(f"{'='*65}")
    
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
    print(f"{'='*65}\n")

def main():
    parser = argparse.ArgumentParser(description="Life Satisfaction ML & Explainable AI Prediction App")
    parser.add_argument("--demo", action="store_true", help="Run automated demonstration on all archetypes")
    args = parser.parse_args()
    
    print("\n-----------------------------------------------------------")
    print("  Life Satisfaction Predictor & Explainable AI (XAI) CLI")
    print("-----------------------------------------------------------")
    
    predictor = LifeSatisfactionPredictor()
    
    if args.demo:
        for key, archetype in ARCHETYPES.items():
            display_prediction(predictor, archetype['name'], archetype['data'])
        return
        
    print("\nSelect an option:")
    print(" 1) Evaluate 'Well-Balanced Professional' profile")
    print(" 2) Evaluate 'High-Stress Overworked Worker' profile")
    print(" 3) Evaluate 'Peaceful Retiree in Nature' profile")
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
