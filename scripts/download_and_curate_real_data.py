"""
Downloads and curates the real-life Kaggle World Happiness Report & Life Satisfaction Dataset.
Source: Gallup World Poll / World Happiness Report (Kaggle dataset: ahsan81/world-happiness-report)
"""

import os
import urllib.request
import pandas as pd
import numpy as np

def fetch_and_curate_real_dataset():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    url_whr = 'https://raw.githubusercontent.com/SiddharthMishra1996/World-Happiness-Index/master/world-happiness-report.csv'
    url_2020 = 'https://raw.githubusercontent.com/AlyBoolani/WorldHappinessReport/master/2020.csv'
    
    print("[1/3] Downloading real-life dataset from Kaggle/GitHub mirror...")
    df_whr = pd.read_csv(url_whr)
    df_2020 = pd.read_csv(url_2020)
    
    # Map regional indicators
    region_map = dict(zip(df_2020['Country name'], df_2020['Regional indicator']))
    df_whr['Regional_Indicator'] = df_whr['Country name'].map(region_map)
    
    # Fill remaining unmapped regions with broad continent heuristics
    fill_regions = {
        'Angola': 'Sub-Saharan Africa',
        'Belize': 'Latin America and Caribbean',
        'Bhutan': 'South Asia',
        'Central African Republic': 'Sub-Saharan Africa',
        'Cuba': 'Latin America and Caribbean',
        'Djibouti': 'Sub-Saharan Africa',
        'Guyana': 'Latin America and Caribbean',
        'Oman': 'Middle East and North Africa',
        'Qatar': 'Middle East and North Africa',
        'Somalia': 'Sub-Saharan Africa',
        'Somaliland region': 'Sub-Saharan Africa',
        'South Sudan': 'Sub-Saharan Africa',
        'Sudan': 'Sub-Saharan Africa',
        'Suriname': 'Latin America and Caribbean',
        'Syria': 'Middle East and North Africa',
        'Trinidad and Tobago': 'Latin America and Caribbean',
        'Venezuela': 'Latin America and Caribbean'
    }
    for country, reg in fill_regions.items():
        df_whr.loc[df_whr['Country name'] == country, 'Regional_Indicator'] = reg
        
    df_whr['Regional_Indicator'] = df_whr['Regional_Indicator'].fillna('Other')
    
    # Rename columns to standardized clean snake/camel case
    column_mapping = {
        'Country name': 'Country_Name',
        'year': 'Year',
        'Life Ladder': 'Life_Satisfaction_Score',
        'Log GDP per capita': 'Log_GDP_per_Capita',
        'Social support': 'Social_Support',
        'Healthy life expectancy at birth': 'Healthy_Life_Expectancy',
        'Freedom to make life choices': 'Freedom_Life_Choices',
        'Generosity': 'Generosity',
        'Perceptions of corruption': 'Perceptions_of_Corruption',
        'Positive affect': 'Positive_Affect',
        'Negative affect': 'Negative_Affect'
    }
    df = df_whr.rename(columns=column_mapping)
    
    # Reorder columns
    cols = [
        'Country_Name',
        'Regional_Indicator',
        'Year',
        'Log_GDP_per_Capita',
        'Social_Support',
        'Healthy_Life_Expectancy',
        'Freedom_Life_Choices',
        'Generosity',
        'Perceptions_of_Corruption',
        'Positive_Affect',
        'Negative_Affect',
        'Life_Satisfaction_Score'
    ]
    df = df[cols]
    
    # Generate categorical classification target: Low (< 4.80), Medium (4.80 - 6.20), High (> 6.20)
    df['Satisfaction_Level'] = pd.cut(
        df['Life_Satisfaction_Score'],
        bins=[-np.inf, 4.80, 6.20, np.inf],
        labels=['Low', 'Medium', 'High']
    )
    
    # Save curated real-life dataset
    output_path = os.path.join(data_dir, 'life_satisfaction_dataset.csv')
    df.to_csv(output_path, index=False)
    
    print(f"[2/3] Curated real-life dataset saved to: {output_path}")
    print(f"      Total Records: {len(df)} | Unique Countries: {df['Country_Name'].nunique()} | Features: {df.shape[1]}")
    print("\n[3/3] Target Distribution:")
    print("      Continuous Score Summary:")
    print(df['Life_Satisfaction_Score'].describe())
    print("\n      Categorical Level Breakdown:")
    print(df['Satisfaction_Level'].value_counts())
    
    return df

if __name__ == '__main__':
    fetch_and_curate_real_dataset()
