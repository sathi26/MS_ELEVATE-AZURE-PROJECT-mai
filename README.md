# 🏠 House Price Predictor

A professional Machine Learning project that predicts house prices based on key features using Linear Regression. This project includes data generation, model training, evaluation, and an interactive web application built with Streamlit.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Machine Learning Approach](#machine-learning-approach)
- [Technologies Used](#technologies-used)
- [Results](#results)
- [Future Improvements](#future-improvements)

## 🎯 Overview

The House Price Predictor is an end-to-end machine learning project that demonstrates the complete ML pipeline:

1. **Data Generation**: Creates a synthetic dataset of 1,000 houses with realistic features
2. **Model Training**: Trains a Linear Regression model to predict house prices
3. **Visualization**: Generates correlation heatmaps and scatter plots for data analysis
4. **Web Application**: Provides an interactive interface for real-time price predictions

## ✨ Features

- **Synthetic Data Generation**: Creates realistic housing datasets with configurable parameters
- **Linear Regression Model**: Trained using Scikit-Learn with train-test split validation
- **Model Evaluation**: Comprehensive metrics including R² score, RMSE, and MAE
- **Data Visualizations**: 
  - Correlation heatmap showing feature relationships
  - Scatter plots for area vs price analysis
  - Predicted vs actual price comparison
- **Interactive Web App**: User-friendly Streamlit interface with sliders for feature input
- **Real-time Predictions**: Instant price predictions based on user inputs

## 📁 Project Structure

```
CO_PILOT/
│
├── data/                      # Dataset directory
│   └── housing_data.csv       # Generated housing dataset
│
├── models/                     # Trained models directory
│   └── house_price_model.pkl  # Saved Linear Regression model
│
├── plots/                      # Visualization directory
│   ├── correlation_heatmap.png
│   ├── area_vs_price.png
│   └── predicted_vs_actual.png
│
├── generate_data.py           # Script to generate synthetic dataset
├── train_model.py             # Script to train and evaluate the model
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies
├── .gitignore                 # Git ignore file
└── README.md                  # Project documentation
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Step 1: Clone or Download the Repository

```bash
cd CO_PILOT
```

### Step 2: Install Dependencies

Install all required packages using pip:

```bash
pip install -r requirements.txt
```

This will install:
- `pandas` - Data manipulation and analysis
- `scikit-learn` - Machine learning library
- `streamlit` - Web application framework
- `matplotlib` - Plotting library
- `seaborn` - Statistical data visualization
- `joblib` - Model serialization
- `numpy` - Numerical computing
- `Pillow` - Image processing

## 💻 Usage

### Step 1: Generate the Dataset

First, create the synthetic housing dataset:

```bash
python generate_data.py
```

This will create `data/housing_data.csv` with 1,000 house records.

### Step 2: Train the Model

Train the Linear Regression model and generate visualizations:

```bash
python train_model.py
```

This script will:
- Load the dataset
- Split data into training and testing sets (80-20)
- Train the Linear Regression model
- Display model performance metrics (R² score, RMSE, MAE)
- Save the trained model to `models/house_price_model.pkl`
- Generate and save visualization plots to `plots/`

### Step 3: Run the Web Application

Launch the Streamlit web application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

**Using the App:**
1. Use the sidebar sliders to input house features:
   - Area (Square Feet): 800 - 5,000 sqft
   - Number of Bedrooms: 1 - 5
   - Number of Bathrooms: 1 - 4
   - Age of House: 0 - 50 years
2. View the predicted price in the main panel
3. Explore the data visualizations below
4. Review model information and feature impacts

## 🧠 Machine Learning Approach

### Algorithm: Linear Regression

Linear Regression is a supervised learning algorithm that models the relationship between a dependent variable (house price) and one or more independent variables (features) using a linear equation:

**Price = β₀ + β₁×Area + β₂×Bedrooms + β₃×Bathrooms + β₄×Age**

Where:
- β₀ is the intercept (base price)
- β₁, β₂, β₃, β₄ are coefficients for each feature

### Model Training Process

1. **Data Preparation**: 
   - Features: Area_sqft, Bedrooms, Bathrooms, Age_of_House
   - Target: Price
   - Train-Test Split: 80% training, 20% testing

2. **Model Training**:
   - Uses Scikit-Learn's `LinearRegression` class
   - Fits the model on training data
   - Learns optimal coefficients through Ordinary Least Squares (OLS)

3. **Model Evaluation**:
   - **R² Score**: Measures the proportion of variance explained (closer to 1.0 is better)
   - **RMSE**: Root Mean Squared Error (lower is better)
   - **MAE**: Mean Absolute Error (lower is better)

4. **Model Persistence**:
   - Model saved using `joblib` for easy loading in the web application

### Why Linear Regression?

- **Interpretability**: Easy to understand and explain feature contributions
- **Efficiency**: Fast training and prediction times
- **Baseline Model**: Excellent starting point for regression problems
- **No Hyperparameters**: Simple to implement without tuning

## 🛠️ Technologies Used

- **Python 3.8+**: Programming language
- **Pandas**: Data manipulation and CSV handling
- **NumPy**: Numerical operations and array handling
- **Scikit-Learn**: Machine learning model training and evaluation
- **Matplotlib**: Plotting and visualization
- **Seaborn**: Statistical visualizations and heatmaps
- **Streamlit**: Interactive web application framework
- **Joblib**: Model serialization and loading

## 📊 Results

The trained model typically achieves:
- **R² Score**: ~0.85-0.95 (indicating good fit)
- **RMSE**: Varies based on data, but provides meaningful error estimates
- **Feature Importance**: Area typically has the highest impact on price

Model performance can be viewed in the console output after running `train_model.py` and in the visualization plots.

## 🔮 Future Improvements

Potential enhancements for this project:

1. **Advanced Models**: 
   - Random Forest Regressor
   - Gradient Boosting (XGBoost, LightGBM)
   - Neural Networks

2. **Feature Engineering**:
   - Location-based features
   - Interaction terms (e.g., Area × Bedrooms)
   - Polynomial features

3. **Data Enhancements**:
   - Real-world dataset integration
   - Additional features (location, amenities, etc.)
   - Data cleaning and preprocessing pipelines

4. **Application Features**:
   - Multiple model comparison
   - Prediction confidence intervals
   - Historical prediction tracking
   - Export predictions to CSV

5. **Model Deployment**:
   - Docker containerization
   - Cloud deployment (AWS, GCP, Azure)
   - API endpoint creation

## 📝 Notes

- The dataset is synthetic and generated for demonstration purposes
- Model performance may vary slightly due to random seed variations
- For production use, consider using real-world datasets and more sophisticated models

## 👤 Author

Machine Learning Engineer - Internship Project

## 📄 License

This project is created for educational and internship purposes.

---

**Happy Predicting! 🏠💰**
