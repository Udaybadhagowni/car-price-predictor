# 📄 webapp/app.py - UPDATED WITH CORRECT FEATURES
import streamlit as st
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.pipeline import CarPriceModel

# Page configuration
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        background-color: #F0F9FF;
        padding: 2rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin-top: 2rem;
    }
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        font-weight: bold;
        padding: 0.5rem 2rem;
        border-radius: 5px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #2563EB;
    }
    .warning-box {
        background-color: #FEF3C7;
        padding: 1rem;
        border-radius: 5px;
        border-left: 5px solid #F59E0B;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)


# Load model once and cache it
@st.cache_resource
def load_model():
    """Load the trained model with caching"""
    try:
        model = CarPriceModel.load()
        st.success("✅ Model loaded successfully!")
        return model
    except Exception as e:
        st.error(f"❌ Failed to load model: {str(e)}")
        st.info("💡 Please train the model first: `python train.py`")
        return None


# App title
st.markdown('<h1 class="main-header">🚗 Car Price Predictor</h1>', unsafe_allow_html=True)
st.markdown("### Predict the market value of any car instantly")

# Load model
model = load_model()

if model is None:
    st.stop()

# Get feature names from model for debugging
if hasattr(model, 'feature_names_') and model.feature_names_:
    st.sidebar.markdown("### 🔍 Model Info")
    st.sidebar.info(f"**Features expected:** {len(model.feature_names_)}")
    with st.sidebar.expander("View expected features"):
        for i, feature in enumerate(model.feature_names_, 1):
            st.write(f"{i}. {feature}")

# Main form for single prediction
with st.form("prediction_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("📝 Basic Info")

        # Make sure these match your training data columns
        brand = st.selectbox(
            "Brand *",
            ["Toyota", "Honda", "Ford", "BMW", "Mercedes-Benz", "Audi",
             "Hyundai", "Kia", "Chevrolet", "Nissan", "Volkswagen", "Tesla",
             "Genesis", "Lexus", "Mazda", "Subaru"]
        )

        model_name = st.text_input("Model *", value="Camry", help="e.g., Camry, Civic, 3 Series")

        model_year = st.slider(
            "Model Year *",
            min_value=1990,
            max_value=2024,
            value=2020,
            step=1
        )

        mileage = st.number_input(
            "Mileage (miles) *",
            min_value=0,
            max_value=300000,
            value=30000,
            step=1000,
            help="Total miles driven"
        )

    with col2:
        st.subheader("🔧 Specifications")

        engine = st.selectbox(
            "Engine Type *",
            ["I4 2.0L", "V6 3.5L", "V8 5.0L", "Electric", "Hybrid", "Diesel",
             "I3 1.0L", "I4 1.5L", "I4 2.5L", "V6 2.7L", "V6 3.0L", "V8 6.2L"]
        )

        horsepower = st.number_input(
            "Horsepower *",
            min_value=50,
            max_value=1000,
            value=200,
            step=10,
            help="Engine power in HP"
        )

        transmission = st.selectbox(
            "Transmission *",
            ["Automatic", "Manual", "CVT", "Dual-Clutch", "7-Speed Automatic", "8-Speed Automatic",
             "5-Speed Automatic", "6-Speed Automatic", "9-Speed Automatic", "10-Speed Automatic"]
        )

        fuel_type = st.selectbox(
            "Fuel Type *",
            ["Gasoline", "Diesel", "Electric", "Hybrid", "Plug-in Hybrid"]
        )

    with col3:
        st.subheader("🎨 Features & Condition")

        ext_color = st.selectbox(
            "Exterior Color *",
            ["Black", "White", "Silver", "Gray", "Blue", "Red", "Green", "Brown", "Yellow"]
        )

        int_color = st.selectbox(
            "Interior Color *",
            ["Black", "Beige", "Brown", "Gray", "White", "Red", "Blue"]
        )

        accident = st.selectbox(
            "Accident History *",
            ["None", "At least 1", "Multiple", "Major", "Minor"]
        )

        clean_title = st.radio(
            "Clean Title *",
            ["Yes", "No", "Salvage", "Rebuilt"]
        )

    # Add ID field (hidden or optional)
    car_id = st.text_input("Car ID (Optional)", value="CAR001", help="Unique identifier for the car")

    # Submit button
    submitted = st.form_submit_button("🚀 Predict Price", use_container_width=True)

# Prediction logic
if submitted and model:
    try:
        # Create input dictionary with ALL expected features
        # IMPORTANT: These must match the features your model was trained with!
        car_data = {
            'id': car_id,  # Add ID field
            'brand': brand,
            'model': model_name,  # Add model name
            'model_year': model_year,
            'engine': engine,
            'horsepower': float(horsepower),
            'transmission': transmission,
            'fuel_type': fuel_type,  # Add fuel type
            'ext_col': ext_color,
            'int_col': int_color,
            'accident': accident,
            'clean_title': clean_title,
            'milage': float(mileage),  # Note: Check if your training data uses 'mileage' or 'milage'
        }

        # Debug: Show what we're sending
        with st.expander("🔍 Debug: Input Data"):
            st.json(car_data)
            if hasattr(model, 'feature_names_'):
                st.write(f"**Model expects:** {len(model.feature_names_)} features")
                st.write(f"**We're sending:** {len(car_data)} features")

                # Check missing features
                missing = set(model.feature_names_) - set(car_data.keys())
                extra = set(car_data.keys()) - set(model.feature_names_)

                if missing:
                    st.warning(f"⚠️ Missing features: {missing}")
                if extra:
                    st.info(f"ℹ️ Extra features: {extra}")

        # Convert to DataFrame
        input_df = pd.DataFrame([car_data])

        # Show loading
        with st.spinner("🔍 Analyzing car details and predicting price..."):
            # Make prediction
            predicted_price = model.predict(input_df)[0]

            # Display result
            st.markdown("---")
            st.markdown('<div class="prediction-box">', unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("📊 Predicted Price", f"${predicted_price:,.2f}")

            with col2:
                # Calculate age
                current_year = 2024
                car_age = current_year - model_year
                st.metric("📅 Car Age", f"{car_age} years")

            with col3:
                # Price per year
                price_per_year = predicted_price / max(car_age, 1)
                st.metric("💰 Price/Year", f"${price_per_year:,.0f}")

            # Detailed breakdown
            st.markdown("---")
            st.subheader("📋 Car Details")

            details_col1, details_col2 = st.columns(2)
            with details_col1:
                st.write(f"**Brand:** {brand}")
                st.write(f"**Model:** {model_name}")
                st.write(f"**Year:** {model_year}")
                st.write(f"**Engine:** {engine}")

            with details_col2:
                st.write(f"**Transmission:** {transmission}")
                st.write(f"**Fuel Type:** {fuel_type}")
                st.write(f"**Mileage:** {mileage:,} miles")
                st.write(f"**Condition:** {accident} accidents")

            st.markdown('</div>', unsafe_allow_html=True)

            # Download single prediction
            result_df = pd.DataFrame([{
                **car_data,
                'predicted_price': predicted_price,
                'prediction_date': pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                'confidence': 'High'
            }])

            # Convert to CSV
            csv_data = result_df.to_csv(index=False)

            st.download_button(
                label="📥 Download This Prediction",
                data=csv_data,
                file_name=f"car_prediction_{brand}_{model_name}_{model_year}.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error(f"❌ Prediction failed: {str(e)}")

        # Show troubleshooting help
        with st.expander("🛠️ Troubleshooting Help"):
            st.markdown("""
            ### Common Issues:

            1. **Missing Features**: The model expects specific features that aren't provided
            2. **Feature Name Mismatch**: Check spelling (e.g., 'mileage' vs 'milage')
            3. **Data Types**: Ensure numerical fields are numbers, not strings

            ### To Fix:

            ```python
            # Check what features your model expects:
            print(model.feature_names_)

            # Make sure your input has ALL those features
            car_data = {
                'id': 'CAR001',
                'brand': 'Toyota',
                'model': 'Camry',
                # ... etc
            }
            ```
            """)

# Add model information section
with st.expander("ℹ️ Model Information"):
    if model:
        try:
            model_info = model.get_model_info()

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Model Type", model_info.get('model_type', 'XGBoost'))
                st.metric("Features Used", model_info.get('num_features', 'N/A'))
            with col2:
                st.metric("Training Date", model_info.get('training_date', 'N/A')[:10])
                if model_info.get('metrics'):
                    st.metric("R² Score", f"{model_info['metrics'].get('test_r2', 0):.3f}")

            st.markdown("---")
            st.markdown("""
            ### 🎯 Model Details
            - **Algorithm**: XGBoost Regressor
            - **Purpose**: Predict used car market prices
            - **Input**: 15+ car features
            - **Output**: Estimated market value in USD

            ### 🔧 Features Engineered
            1. **Engine Analysis**: Cylinder count, power-to-weight
            2. **Brand Factors**: Luxury status, reliability score
            3. **Age & Mileage**: Depreciation calculations
            4. **Condition**: Accident history, title status
            5. **Cosmetics**: Color desirability scores
            """)
        except:
            st.info("Model information not available")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center">
    <p>Built with ❤️ using Streamlit & XGBoost | Car Price Predictor v1.0</p>
    <p>Note: Predictions are estimates based on historical data. Actual prices may vary.</p>
</div>
""", unsafe_allow_html=True)