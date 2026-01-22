"""
House Price Predictor - Data Generation Script (Tamil Nadu Region)

This script generates a synthetic dataset of house prices for Tamil Nadu regions
with realistic features. The dataset includes area, bedrooms, bathrooms, age,
region, and price with added noise to simulate real-world data variability.
"""

import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Number of houses to generate
NUM_HOUSES = 1000

# Tamil Nadu regions/cities with their price multipliers
# Prices are in INR per square foot
TAMIL_NADU_REGIONS = {
    'Chennai': {'base_rate': 6000, 'multiplier': 1.0},  # Most expensive
    'Coimbatore': {'base_rate': 4000, 'multiplier': 0.67},
    'Madurai': {'base_rate': 3500, 'multiplier': 0.58},
    'Trichy': {'base_rate': 3200, 'multiplier': 0.53},
    'Salem': {'base_rate': 2800, 'multiplier': 0.47},
    'Erode': {'base_rate': 2600, 'multiplier': 0.43},
    'Tirunelveli': {'base_rate': 2500, 'multiplier': 0.42},
    'Thanjavur': {'base_rate': 2400, 'multiplier': 0.40},
    'Vellore': {'base_rate': 2700, 'multiplier': 0.45},
    'Dindigul': {'base_rate': 2300, 'multiplier': 0.38}
}

# Generate synthetic house data
print("Generating synthetic housing dataset for Tamil Nadu regions...")

# Assign regions to houses (weighted distribution - more houses in major cities)
region_names = list(TAMIL_NADU_REGIONS.keys())
region_weights = [0.25, 0.15, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.06, 0.06]  # Chennai gets more weight
regions = np.random.choice(region_names, NUM_HOUSES, p=region_weights)

# Area in square feet (ranging from 600 to 4000 sqft - typical for Tamil Nadu)
area_sqft = np.random.normal(1500, 500, NUM_HOUSES)
area_sqft = np.clip(area_sqft, 600, 4000)  # Clip to realistic range

# Bedrooms (1 to 5 bedrooms)
bedrooms = np.random.choice([1, 2, 3, 4, 5], NUM_HOUSES, p=[0.15, 0.25, 0.35, 0.20, 0.05])

# Bathrooms (1 to 4 bathrooms, typically correlated with bedrooms)
bathrooms = bedrooms + np.random.choice([-1, 0, 1], NUM_HOUSES, p=[0.2, 0.6, 0.2])
bathrooms = np.clip(bathrooms, 1, 4)

# Age of house in years (0 to 40 years - typical for Tamil Nadu)
age_of_house = np.random.exponential(12, NUM_HOUSES)
age_of_house = np.clip(age_of_house, 0, 40)

# Generate price based on features with region-specific pricing
# Price calculation: (Area * region_base_rate) + bedrooms * bonus + bathrooms * bonus - age * depreciation
bedroom_bonus = 300000  # Rs. 3 lakh per bedroom
bathroom_bonus = 200000  # Rs. 2 lakh per bathroom
age_depreciation = 15000  # Rs. 15,000 reduction per year of age

price = np.zeros(NUM_HOUSES)

for i in range(NUM_HOUSES):
    region = regions[i]
    base_rate = TAMIL_NADU_REGIONS[region]['base_rate']
    
    # Calculate base price
    base_price = area_sqft[i] * base_rate
    
    # Add feature bonuses
    feature_price = (
        base_price +
        bedrooms[i] * bedroom_bonus +
        bathrooms[i] * bathroom_bonus -
        age_of_house[i] * age_depreciation
    )
    
    price[i] = feature_price

# Add random noise (8% of price) to make it more realistic
noise = np.random.normal(0, price * 0.08, NUM_HOUSES)
price = price + noise

# Ensure prices are positive and realistic (minimum 15 lakhs)
price = np.maximum(price, 1500000)

# Round values for better readability
area_sqft = np.round(area_sqft, 0)
bedrooms = bedrooms.astype(int)
bathrooms = bathrooms.astype(int)
age_of_house = np.round(age_of_house, 1)
price = np.round(price, 2)

# Create DataFrame
housing_data = pd.DataFrame({
    'Region': regions,
    'Area_sqft': area_sqft,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age_of_House': age_of_house,
    'Price': price
})

# Save to CSV
output_path = 'data/housing_data.csv'
housing_data.to_csv(output_path, index=False)

print(f"Dataset generated successfully!")
print(f"Shape: {housing_data.shape}")
print(f"\nRegion distribution:")
print(housing_data['Region'].value_counts())
print(f"\nFirst few rows:")
print(housing_data.head())
print(f"\nDataset statistics:")
print(housing_data.describe())
print(f"\nPrice by region (in Lakhs):")
for region in region_names:
    region_data = housing_data[housing_data['Region'] == region]
    if len(region_data) > 0:
        avg_price_lakhs = region_data['Price'].mean() / 100000
        print(f"  {region}: Rs. {avg_price_lakhs:.2f} Lakhs (avg)")
print(f"\nDataset saved to: {output_path}")
