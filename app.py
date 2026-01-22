"""
House Price Predictor - Streamlit Web Application

This application allows users to predict house prices by inputting
house features through an interactive interface.
"""

import streamlit as st
import pandas as pd
import joblib
import os
from PIL import Image

# Tamil Nadu regions - MUST match the order used by pd.get_dummies() during training
# This order is determined by the unique values in the Region column of the training data
TAMIL_NADU_REGIONS = [
    'Chennai', 'Coimbatore', 'Dindigul', 'Erode', 'Madurai',
    'Salem', 'Thanjavur', 'Tirunelveli', 'Trichy', 'Vellore'
]

# Currency conversion: 1 USD = 83 INR (for backward compatibility)
USD_TO_INR = 83

# Page configuration
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 2rem 0;
    }
    .prediction-value {
        font-size: 2.5rem;
        font-weight: bold;
        color: #28a745;
    }
    </style>
    """, unsafe_allow_html=True)

# Load the trained model and feature names
@st.cache_data
def load_model_and_features():
    """Load the trained model and feature names from disk."""
    model_path = 'models/house_price_model.pkl'
    feature_names_path = 'models/feature_names.pkl'
    
    if not os.path.exists(model_path):
        st.error(
            f"Model not found at {model_path}. "
            "Please run train_model.py first to train and save the model."
        )
        return None, None
    
    model = joblib.load(model_path)
    
    # Load feature names if available, otherwise use default order
    if os.path.exists(feature_names_path):
        feature_names = joblib.load(feature_names_path)
    else:
        # Fallback to default order (for backward compatibility)
        feature_names = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_of_House']
        feature_names.extend([f'Region_{reg}' for reg in TAMIL_NADU_REGIONS])
    
    return model, feature_names

# Load model and feature names
model, saved_feature_names = load_model_and_features()

# Main title
st.markdown('<h1 class="main-header">🏠 House Price Predictor - Tamil Nadu</h1>', unsafe_allow_html=True)
st.markdown("---")

# Sidebar for user inputs
st.sidebar.header("📊 Input House Features")

# Region selection
region = st.sidebar.selectbox(
    "Region/City",
    options=TAMIL_NADU_REGIONS,
    index=0,  # Default to Chennai
    help="Select the region/city in Tamil Nadu"
)

# Input sliders
area_sqft = st.sidebar.slider(
    "Area (Square Feet)",
    min_value=600,
    max_value=4000,
    value=1500,
    step=50,
    help="Total area of the house in square feet"
)

bedrooms = st.sidebar.slider(
    "Number of Bedrooms",
    min_value=1,
    max_value=5,
    value=3,
    step=1,
    help="Number of bedrooms in the house"
)

bathrooms = st.sidebar.slider(
    "Number of Bathrooms",
    min_value=1,
    max_value=4,
    value=2,
    step=1,
    help="Number of bathrooms in the house"
)

age_of_house = st.sidebar.slider(
    "Age of House (Years)",
    min_value=0,
    max_value=40,
    value=10,
    step=1,
    help="Age of the house in years"
)

# Display input summary
st.sidebar.markdown("---")
st.sidebar.subheader("📋 Input Summary")
st.sidebar.write(f"**Region:** {region}")
st.sidebar.write(f"**Area:** {area_sqft:,} sqft")
st.sidebar.write(f"**Bedrooms:** {bedrooms}")
st.sidebar.write(f"**Bathrooms:** {bathrooms}")
st.sidebar.write(f"**Age:** {age_of_house} years")

# Main content area
if model is not None and saved_feature_names is not None:
    # Prepare input data with region one-hot encoding
    # Use the exact feature order from training
    feature_names = saved_feature_names
    
    # Create input data dictionary
    input_dict = {}
    
    # Add base features
    input_dict['Area_sqft'] = [area_sqft]
    input_dict['Bedrooms'] = [bedrooms]
    input_dict['Bathrooms'] = [bathrooms]
    input_dict['Age_of_House'] = [age_of_house]
    
    # Add region one-hot encoded columns (all regions, matching the saved feature order)
    for feature_name in feature_names:
        if feature_name.startswith('Region_'):
            region_name = feature_name.replace('Region_', '')
            input_dict[feature_name] = [1 if region_name == region else 0]
    
    # Create DataFrame with columns in the exact order from training
    input_data = pd.DataFrame(input_dict, columns=feature_names)
    
    # Make prediction
    try:
        prediction = model.predict(input_data)[0]
    except Exception as e:
        st.error(f"Prediction error: {str(e)}")
        st.info("Please ensure the model was trained with region features.")
        prediction = None
    
    # Display prediction
    if prediction is not None:
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col2:
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
            st.markdown("### Predicted House Price")
            prediction_lakhs = prediction / 100000
            st.markdown(f'<div class="prediction-value">₹{prediction:,.2f}</div>', unsafe_allow_html=True)
            st.markdown(f'<div style="text-align: center; margin-top: 10px; color: #666;">({prediction_lakhs:.2f} Lakhs)</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Display visualizations
    st.header("📈 Data Visualizations")
    
    # Load and display plots
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Correlation Heatmap")
        heatmap_path = 'plots/correlation_heatmap.png'
        if os.path.exists(heatmap_path):
            heatmap_img = Image.open(heatmap_path)
            st.image(heatmap_img, width='stretch')
        else:
            st.warning("Correlation heatmap not found. Please run train_model.py to generate plots.")
    
    with col2:
        st.subheader("Area vs Price")
        scatter_path = 'plots/area_vs_price.png'
        if os.path.exists(scatter_path):
            scatter_img = Image.open(scatter_path)
            st.image(scatter_img, width='stretch')
        else:
            st.warning("Scatter plot not found. Please run train_model.py to generate plots.")
    
    # Additional plot if available
    pred_vs_actual_path = 'plots/predicted_vs_actual.png'
    if os.path.exists(pred_vs_actual_path):
        st.subheader("Model Performance: Predicted vs Actual")
        pred_img = Image.open(pred_vs_actual_path)
        st.image(pred_img, width='stretch')
    
    # Model information
    st.markdown("---")
    st.header("ℹ️ Model Information")
    
    # Get coefficients (needed for both display and impact calculation)
    coefficients = model.coef_
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Model Coefficients")
        # Use feature names from input_data (already defined above)
        
        # Display coefficients (limit to main features for readability)
        main_features = ['Area_sqft', 'Bedrooms', 'Bathrooms', 'Age_of_House']
        for feature in main_features:
            if feature in feature_names:
                idx = feature_names.index(feature)
                st.write(f"**{feature}:** ₹{coefficients[idx]:,.2f}")
        
        # Show region coefficient if available
        region_col = f'Region_{region}'
        if region_col in feature_names:
            idx = feature_names.index(region_col)
            st.write(f"**{region_col}:** ₹{coefficients[idx]:,.2f}")
        
        st.write(f"**Intercept:** ₹{model.intercept_:,.2f}")
    
    with col2:
        st.subheader("About the Model")
        st.write("""
        This model uses **Linear Regression** to predict house prices for Tamil Nadu regions based on:
        - House area (square feet)
        - Number of bedrooms
        - Number of bathrooms
        - Age of the house
        - Region/City location (10 major Tamil Nadu cities)
        
        The model was trained on a synthetic dataset of 1,000 houses across Tamil Nadu
        and uses standard machine learning techniques to provide accurate predictions
        specific to each region's market conditions.
        """)
    
    # Feature impact explanation
    st.markdown("---")
    st.subheader("💡 How Features Affect Price")
    
    # Calculate feature impacts
    try:
        area_idx = feature_names.index('Area_sqft')
        bedroom_idx = feature_names.index('Bedrooms')
        bathroom_idx = feature_names.index('Bathrooms')
        age_idx = feature_names.index('Age_of_House')
        region_idx = feature_names.index(f'Region_{region}') if f'Region_{region}' in feature_names else None
        
        area_impact = area_sqft * coefficients[area_idx]
        bedroom_impact = bedrooms * coefficients[bedroom_idx]
        bathroom_impact = bathrooms * coefficients[bathroom_idx]
        age_impact = age_of_house * coefficients[age_idx]
        region_impact = coefficients[region_idx] if region_idx is not None else 0
        
        impact_text = f"""
        Based on your inputs:
        - **Area Impact:** ₹{area_impact:,.2f} (Area × ₹{coefficients[area_idx]:,.2f}/sqft)
        - **Bedrooms Impact:** ₹{bedroom_impact:,.2f} (Bedrooms × ₹{coefficients[bedroom_idx]:,.2f})
        - **Bathrooms Impact:** ₹{bathroom_impact:,.2f} (Bathrooms × ₹{coefficients[bathroom_idx]:,.2f})
        - **Age Impact:** ₹{age_impact:,.2f} (Age × ₹{coefficients[age_idx]:,.2f}/year)
        - **Region Impact:** ₹{region_impact:,.2f} ({region})
        - **Base Price:** ₹{model.intercept_:,.2f}
        """
    except:
        impact_text = "Feature impact calculation unavailable for this model version."
    st.markdown(impact_text)

else:
    st.error("Model could not be loaded. Please ensure the model file exists.")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; padding: 20px;'>"
    "House Price Predictor - Machine Learning Project | Built with Streamlit"
    "</div>",
    unsafe_allow_html=True
)
