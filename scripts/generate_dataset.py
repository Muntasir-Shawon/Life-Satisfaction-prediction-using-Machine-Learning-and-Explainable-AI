"""
Dataset Generator for Life Satisfaction Prediction Project
Simulates realistic socio-economic, physical/mental health, social support, and governance indicators
based on empirical well-being metrics (OECD Better Life Index & World Happiness Report).
"""

import numpy as np
import pandas as pd
import os

def generate_life_satisfaction_dataset(n_samples=3000, random_state=42):
    np.random.seed(random_state)
    
    # 1. Demographics & Context
    age = np.random.randint(18, 80, size=n_samples)
    gender = np.random.choice(['Male', 'Female', 'Non-binary'], size=n_samples, p=[0.49, 0.49, 0.02])
    education_level = np.random.choice(
        ['High School', 'Bachelor', 'Master', 'Doctorate', 'Vocational'],
        size=n_samples,
        p=[0.25, 0.40, 0.20, 0.05, 0.10]
    )
    urban_rural = np.random.choice(['Urban', 'Suburban', 'Rural'], size=n_samples, p=[0.55, 0.30, 0.15])
    
    # Education multiplier for income
    edu_weights = {'High School': 0.8, 'Vocational': 0.95, 'Bachelor': 1.25, 'Master': 1.6, 'Doctorate': 1.9}
    edu_mult = np.array([edu_weights[e] for e in education_level])
    
    # 2. Economic Features
    gdp_per_capita_usd = np.random.uniform(15000, 75000, size=n_samples)
    base_income = (gdp_per_capita_usd / 12) * edu_mult * np.random.uniform(0.7, 1.4, size=n_samples)
    household_income_monthly = np.round(np.clip(base_income, 1200, 18000), 2)
    
    employment_status = np.random.choice(
        ['Employed Full-Time', 'Employed Part-Time', 'Self-Employed', 'Unemployed', 'Retired'],
        size=n_samples,
        p=[0.55, 0.12, 0.13, 0.08, 0.12]
    )
    
    # Financial Stress Index (1.0 to 10.0, lower is better)
    emp_stress = {'Employed Full-Time': 4.0, 'Employed Part-Time': 5.5, 'Self-Employed': 5.0, 'Unemployed': 8.0, 'Retired': 3.5}
    base_stress = np.array([emp_stress[s] for s in employment_status])
    financial_stress = np.clip(base_stress - (household_income_monthly / 3500) + np.random.normal(0, 1.2, size=n_samples), 1.0, 10.0)
    financial_stress = np.round(financial_stress, 2)
    
    # 3. Physical & Mental Health
    # Mental health influenced by financial stress, sleep, and random variance
    sleep_hours = np.round(np.clip(np.random.normal(7.1, 1.2, size=n_samples), 4.0, 10.5), 1)
    
    physical_health_score = np.clip(
        8.5 - (age - 18) * 0.045 + (sleep_hours - 7) * 0.35 + np.random.normal(0, 1.1, size=n_samples),
        1.0, 10.0
    )
    physical_health_score = np.round(physical_health_score, 2)
    
    mental_health_index = np.clip(
        7.8 - (financial_stress * 0.45) + (physical_health_score * 0.3) + (sleep_hours - 7) * 0.4 + np.random.normal(0, 1.0, size=n_samples),
        1.0, 10.0
    )
    mental_health_index = np.round(mental_health_index, 2)
    
    healthcare_access_rating = np.round(np.clip(np.random.normal(7.0, 1.8, size=n_samples) + (gdp_per_capita_usd / 30000), 1.0, 10.0), 2)
    
    # 4. Social & Community
    social_support_score = np.round(np.clip(np.random.normal(6.8, 1.7, size=n_samples), 1.0, 10.0), 2)
    family_relationship_quality = np.round(np.clip(np.random.normal(7.2, 1.8, size=n_samples), 1.0, 10.0), 2)
    community_involvement_score = np.round(np.clip(np.random.normal(5.5, 2.1, size=n_samples), 1.0, 10.0), 2)
    generosity_index = np.round(np.clip(np.random.normal(5.0, 2.0, size=n_samples) + (household_income_monthly / 10000), 1.0, 10.0), 2)
    
    # 5. Work & Life Quality
    weekly_working_hours = np.where(
        employment_status == 'Employed Full-Time', np.random.normal(42, 6, size=n_samples),
        np.where(employment_status == 'Employed Part-Time', np.random.normal(22, 5, size=n_samples),
        np.where(employment_status == 'Self-Employed', np.random.normal(46, 10, size=n_samples),
        np.where(employment_status == 'Retired', 0, 5)))
    )
    weekly_working_hours = np.round(np.clip(weekly_working_hours, 0, 75), 1)
    
    work_life_balance_score = np.clip(
        8.5 - (weekly_working_hours / 12) + np.random.normal(0, 1.3, size=n_samples),
        1.0, 10.0
    )
    work_life_balance_score = np.round(work_life_balance_score, 2)
    
    job_satisfaction_score = np.where(
        employment_status == 'Unemployed', 1.5,
        np.clip(work_life_balance_score * 0.5 + (household_income_monthly / 3000) * 0.8 + np.random.normal(2.5, 1.2, size=n_samples), 1.0, 10.0)
    )
    job_satisfaction_score = np.round(job_satisfaction_score, 2)
    
    commute_time_minutes = np.where(
        np.isin(employment_status, ['Unemployed', 'Retired']), 0,
        np.round(np.clip(np.random.exponential(28, size=n_samples) + np.where(urban_rural == 'Urban', 10, 0), 5, 120), 0)
    )
    
    # 6. Freedom & Governance & Environment
    freedom_life_choices = np.round(np.clip(np.random.normal(7.0, 1.6, size=n_samples), 1.0, 10.0), 2)
    perception_of_corruption = np.round(np.clip(np.random.normal(4.5, 2.0, size=n_samples) - (gdp_per_capita_usd / 40000), 1.0, 10.0), 2)
    safety_security_index = np.round(np.clip(np.random.normal(7.4, 1.5, size=n_samples) - (perception_of_corruption * 0.2), 1.0, 10.0), 2)
    trust_in_institutions = np.round(np.clip(10.0 - perception_of_corruption + np.random.normal(0, 1.2, size=n_samples), 1.0, 10.0), 2)
    
    environmental_quality_score = np.round(np.clip(np.random.normal(6.8, 1.6, size=n_samples) + np.where(urban_rural == 'Rural', 1.0, -0.5), 1.0, 10.0), 2)
    air_quality_index = np.round(np.clip(np.random.normal(45, 18, size=n_samples) + np.where(urban_rural == 'Urban', 15, -10), 10, 150), 1)

    # 7. Ground Truth Calculation for Life Satisfaction (Continuous 0.0 - 10.0)
    # Empirical weighting inspired by Cantril Ladder & Well-Being regressions
    raw_life_satisfaction = (
        0.18 * mental_health_index +
        0.14 * physical_health_score +
        0.15 * social_support_score +
        0.12 * family_relationship_quality +
        0.10 * (np.log(household_income_monthly) / np.log(18000) * 10) +
        0.09 * freedom_life_choices +
        0.08 * work_life_balance_score +
        0.06 * safety_security_index +
        0.04 * environmental_quality_score +
        0.04 * trust_in_institutions -
        0.12 * (financial_stress * 0.8) +
        np.random.normal(0, 0.55, size=n_samples)
    )
    
    life_satisfaction_score = np.round(np.clip(raw_life_satisfaction, 1.0, 10.0), 2)
    
    # Categorical classification target: Low (< 6.40), Medium (6.40 - 7.45), High (> 7.45)
    satisfaction_level = pd.cut(
        life_satisfaction_score,
        bins=[-np.inf, 6.40, 7.45, np.inf],
        labels=['Low', 'Medium', 'High']
    )
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Education_Level': education_level,
        'Urban_Rural': urban_rural,
        'Employment_Status': employment_status,
        'Monthly_Income_USD': household_income_monthly,
        'Financial_Stress_Index': financial_stress,
        'Physical_Health_Score': physical_health_score,
        'Mental_Health_Index': mental_health_index,
        'Sleep_Hours_Per_Night': sleep_hours,
        'Healthcare_Access_Rating': healthcare_access_rating,
        'Social_Support_Score': social_support_score,
        'Family_Relationship_Quality': family_relationship_quality,
        'Community_Involvement_Score': community_involvement_score,
        'Generosity_Index': generosity_index,
        'Weekly_Working_Hours': weekly_working_hours,
        'Work_Life_Balance_Score': work_life_balance_score,
        'Job_Satisfaction_Score': job_satisfaction_score,
        'Commute_Time_Minutes': commute_time_minutes,
        'Freedom_Life_Choices': freedom_life_choices,
        'Perception_of_Corruption': perception_of_corruption,
        'Trust_in_Institutions': trust_in_institutions,
        'Safety_Security_Index': safety_security_index,
        'Environmental_Quality_Score': environmental_quality_score,
        'Air_Quality_Index': air_quality_index,
        'Life_Satisfaction_Score': life_satisfaction_score,
        'Satisfaction_Level': satisfaction_level
    })
    
    return df

if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, 'data')
    os.makedirs(output_dir, exist_ok=True)
    df = generate_life_satisfaction_dataset(n_samples=3000, random_state=42)
    output_path = os.path.join(output_dir, 'life_satisfaction_dataset.csv')
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully with shape {df.shape} at: {output_path}")
    print("\nTarget Summary:")
    print(df['Life_Satisfaction_Score'].describe())
    print("\nSatisfaction Level Breakdown:")
    print(df['Satisfaction_Level'].value_counts())
