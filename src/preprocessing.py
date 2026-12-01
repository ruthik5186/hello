"""
Data Preprocessing Module for World Happiness Report (2015-2019)
Author: IDS Final Project Team
"""

import os
import pandas as pd
import numpy as np

# Country name mapping to standardize across all years
COUNTRY_NAME_STANDARDIZATION = {
    'Taiwan Province of China': 'Taiwan',
    'Hong Kong S.A.R., China': 'Hong Kong',
    'Trinidad & Tobago': 'Trinidad and Tobago',
    'Northern Cyprus': 'North Cyprus',
    'North Macedonia': 'Macedonia',
    'Somaliland region': 'Somaliland Region'
}

# Regional mapping for countries not present in 2015/2016
ADDITIONAL_COUNTRY_REGIONS = {
    'Gambia': 'Sub-Saharan Africa',
    'North Macedonia': 'Central and Eastern Europe',
    'Macedonia': 'Central and Eastern Europe',
    'Taiwan': 'Eastern Asia',
    'Hong Kong': 'Eastern Asia',
    'Trinidad and Tobago': 'Latin America and Caribbean',
    'North Cyprus': 'Western Europe',
    'South Sudan': 'Sub-Saharan Africa'
}

def load_and_standardize_year(year: int, raw_dir: str = 'data/raw') -> pd.DataFrame:
    """Load and harmonize a single year of World Happiness data."""
    file_path = os.path.join(raw_dir, f'{year}.csv')
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path)
    
    if year in [2015, 2016]:
        cols = {
            'Country': 'country',
            'Region': 'region',
            'Happiness Rank': 'happiness_rank',
            'Happiness Score': 'happiness_score',
            'Economy (GDP per Capita)': 'gdp_per_capita',
            'Family': 'social_support',
            'Health (Life Expectancy)': 'healthy_life_expectancy',
            'Freedom': 'freedom',
            'Trust (Government Corruption)': 'corruption_perception',
            'Generosity': 'generosity'
        }
    elif year == 2017:
        cols = {
            'Country': 'country',
            'Happiness.Rank': 'happiness_rank',
            'Happiness.Score': 'happiness_score',
            'Economy..GDP.per.Capita.': 'gdp_per_capita',
            'Family': 'social_support',
            'Health..Life.Expectancy.': 'healthy_life_expectancy',
            'Freedom': 'freedom',
            'Generosity': 'generosity',
            'Trust..Government.Corruption.': 'corruption_perception'
        }
    elif year in [2018, 2019]:
        cols = {
            'Overall rank': 'happiness_rank',
            'Country or region': 'country',
            'Score': 'happiness_score',
            'GDP per capita': 'gdp_per_capita',
            'Social support': 'social_support',
            'Healthy life expectancy': 'healthy_life_expectancy',
            'Freedom to make life choices': 'freedom',
            'Generosity': 'generosity',
            'Perceptions of corruption': 'corruption_perception'
        }
    else:
        raise ValueError(f"Unsupported year: {year}")
    
    # Filter and rename available columns
    available_cols = [c for c in cols.keys() if c in df.columns]
    df_clean = df[available_cols].rename(columns=cols).copy()
    
    # Standardize country names
    df_clean['country'] = df_clean['country'].replace(COUNTRY_NAME_STANDARDIZATION).str.strip()
    
    # Add year column
    df_clean['year'] = year
    
    return df_clean


def build_unified_dataset(raw_dir: str = 'data/raw') -> pd.DataFrame:
    """Build a unified, cleaned dataset for all years (2015-2019)."""
    dfs = [load_and_standardize_year(y, raw_dir) for y in range(2015, 2020)]
    
    # Build complete country-to-region reference map from 2015 and 2016
    region_map = {}
    for df in dfs:
        if 'region' in df.columns:
            region_map.update(dict(zip(df['country'], df['region'])))
    region_map.update(ADDITIONAL_COUNTRY_REGIONS)
    
    # Combine datasets
    master_df = pd.concat(dfs, ignore_index=True)
    
    # Fill missing region using the region map
    master_df['region'] = master_df['country'].map(region_map).fillna(master_df['region'])
    
    # Impute missing corruption_perception in 2018 UAE using UAE's historical 2017 & 2019 mean
    uae_mask_missing = (master_df['country'] == 'United Arab Emirates') & (master_df['corruption_perception'].isnull())
    if uae_mask_missing.any():
        uae_corr_mean = master_df[(master_df['country'] == 'United Arab Emirates') & (master_df['corruption_perception'].notnull())]['corruption_perception'].mean()
        master_df.loc[uae_mask_missing, 'corruption_perception'] = round(uae_corr_mean, 5)
    
    # Ensure numeric columns are strictly float
    numeric_cols = [
        'happiness_rank', 'happiness_score', 'gdp_per_capita',
        'social_support', 'healthy_life_expectancy', 'freedom',
        'corruption_perception', 'generosity', 'year'
    ]
    for col in numeric_cols:
        if col in master_df.columns:
            master_df[col] = pd.to_numeric(master_df[col], errors='coerce')
            
    # Rearrange columns logically
    ordered_cols = [
        'year', 'happiness_rank', 'country', 'region', 'happiness_score',
        'gdp_per_capita', 'social_support', 'healthy_life_expectancy',
        'freedom', 'corruption_perception', 'generosity'
    ]
    master_df = master_df[[c for c in ordered_cols if c in master_df.columns]]
    
    return master_df

if __name__ == '__main__':
    df = build_unified_dataset()
    os.makedirs('data/processed', exist_ok=True)
    out_path = 'data/processed/world_happiness_2015_2019_cleaned.csv'
    df.to_csv(out_path, index=False)
    print(f"Unified dataset created successfully: {out_path}")
    print(f"Shape: {df.shape}")
    print(f"Null values:\n{df.isnull().sum()}")
