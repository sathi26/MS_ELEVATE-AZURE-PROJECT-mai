"""
House Price Predictor - Model Training Script

This script loads the housing dataset, trains a Linear Regression model,
evaluates its performance, saves the model, and generates visualization plots.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Currency conversion: 1 USD = 83 INR (for backward compatibility)
USD_TO_INR = 83

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# Load the dataset
print("Loading housing dataset...")
data_path = 'data/housing_data.csv'

if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"Dataset not found at {data_path}. "
        "Please run generate_data.py first to create the dataset."
    )

df = pd.read_csv(data_path)
print(f"Dataset loaded successfully! Shape: {df.shape}")

# Display basic information
print("\nDataset Info:")
print(df.info())
print("\nDataset Statistics:")
print(df.describe())

# Prepare features and target
# Check if Region column exists (for Tamil Nadu dataset)
if 'Region' in df.columns:
    # Use one-hot encoding for Region
    df_encoded = pd.get_dummies(df, columns=['Region'], prefix='Region')
    # Select feature columns (exclude Price)
    feature_cols = [col for col in df_encoded.columns if col != 'Price']
    X = df_encoded[feature_cols]
    print(f"\nFeatures used: {list(X.columns)}")
    print(f"Number of features: {len(X.columns)}")
else:
    # Original dataset without Region
    X = df[['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_of_House']]
    print(f"\nFeatures used: {list(X.columns)}")

y = df['Price']

# Split the data into training and testing sets (80-20 split)
print("\nSplitting data into training and testing sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Testing set size: {X_test.shape[0]}")

# Train the Linear Regression model
print("\nTraining Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate metrics
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_mae = mean_absolute_error(y_train, y_train_pred)
test_mae = mean_absolute_error(y_test, y_test_pred)

# Display model performance
print("\n" + "="*50)
print("MODEL PERFORMANCE METRICS")
print("="*50)
print(f"\nTraining Set:")
print(f"  R-squared Score: {train_r2:.4f}")
print(f"  RMSE: Rs. {train_rmse:,.2f}")
print(f"  MAE: Rs. {train_mae:,.2f}")

print(f"\nTesting Set:")
print(f"  R-squared Score: {test_r2:.4f}")
print(f"  RMSE: Rs. {test_rmse:,.2f}")
print(f"  MAE: Rs. {test_mae:,.2f}")

# Display model coefficients
print("\n" + "="*50)
print("MODEL COEFFICIENTS (in INR)")
print("="*50)
feature_names = list(X.columns)
for feature, coef in zip(feature_names, model.coef_):
    print(f"  {feature}: Rs. {coef:,.2f}")
print(f"  Intercept: Rs. {model.intercept_:,.2f}")

# Save the trained model and feature names
model_path = 'models/house_price_model.pkl'
feature_names_path = 'models/feature_names.pkl'
os.makedirs('models', exist_ok=True)
joblib.dump(model, model_path)
joblib.dump(list(X.columns), feature_names_path)  # Save feature names in the exact order
print(f"\nModel saved to: {model_path}")
print(f"Feature names saved to: {feature_names_path}")

# Create plots directory if it doesn't exist
os.makedirs('plots', exist_ok=True)

# 1. Correlation Heatmap
print("\nGenerating correlation heatmap...")
plt.figure(figsize=(10, 8))
# Use only numeric columns for correlation
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    center=0,
    square=True,
    fmt='.2f',
    cbar_kws={"shrink": 0.8}
)
plt.title('Correlation Heatmap of Housing Features - Tamil Nadu', fontsize=16, pad=20)
plt.tight_layout()
heatmap_path = 'plots/correlation_heatmap.png'
plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Correlation heatmap saved to: {heatmap_path}")

# 2. Scatter Plot: Area vs Price
print("Generating scatter plot (Area vs Price)...")
plt.figure(figsize=(10, 6))
# Prices are already in INR
price_inr = df['Price']
plt.scatter(df['Area_sqft'], price_inr, alpha=0.6, s=50, color='steelblue')
plt.xlabel('Area (Square Feet)', fontsize=12)
plt.ylabel('Price (₹)', fontsize=12)
plt.title('House Price vs Area - Tamil Nadu', fontsize=16, pad=20)
plt.grid(True, alpha=0.3)

# Add trend line
z = np.polyfit(df['Area_sqft'], price_inr, 1)
p = np.poly1d(z)
plt.plot(df['Area_sqft'], p(df['Area_sqft']), "r--", alpha=0.8, linewidth=2, label='Trend Line')
plt.legend()

plt.tight_layout()
scatter_path = 'plots/area_vs_price.png'
plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Scatter plot saved to: {scatter_path}")

# 3. Additional plot: Predicted vs Actual (for model evaluation)
print("Generating predicted vs actual plot...")
plt.figure(figsize=(10, 6))
# Prices are already in INR
y_test_inr = y_test
y_test_pred_inr = y_test_pred
plt.scatter(y_test_inr, y_test_pred_inr, alpha=0.6, s=50, color='green')
plt.plot([y_test_inr.min(), y_test_inr.max()], [y_test_inr.min(), y_test_inr.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price (₹)', fontsize=12)
plt.ylabel('Predicted Price (₹)', fontsize=12)
plt.title('Model Performance: Predicted vs Actual Prices - Tamil Nadu', fontsize=16, pad=20)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
pred_vs_actual_path = 'plots/predicted_vs_actual.png'
plt.savefig(pred_vs_actual_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Predicted vs actual plot saved to: {pred_vs_actual_path}")

print("\n" + "="*50)
print("TRAINING COMPLETE!")
print("="*50)
print(f"\nModel Accuracy (R-squared): {test_r2:.4f}")
print(f"All plots saved to the 'plots/' directory.")
