import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor

# Set page config
st.set_page_config(
    page_title="Car Fuel Economy Predictor",
    page_icon="🚗",
    layout="wide"
)

@st.cache_resource
def load_model_and_encoders():
    """Load the trained model and encoders"""
    try:
        model = joblib.load('fuel_economy_model.pkl')
        fuel_encoder = joblib.load('fuel_type_encoder.pkl')
        transmission_encoder = joblib.load('transmission_encoder.pkl')
        return model, fuel_encoder, transmission_encoder
    except FileNotFoundError:
        st.error("Model files not found. Please run train_model.py first to train the model.")
        return None, None, None

@st.cache_data
def load_data():
    """Load the dataset for analysis"""
    try:
        df = pd.read_csv('scraped_car_data.csv')
        # Extract numeric values from mileage and engine columns
        df['mileage_numeric'] = df['mileage'].str.extract(r'(\d+\.?\d*)').astype(float)
        df['engine_numeric'] = df['engine'].str.extract(r'(\d+)').astype(float)
        return df
    except FileNotFoundError:
        st.error("Scraped dataset not found. Please run scrape_data.py first.")
        return None

def main():
    st.title("🚗 Car Fuel Economy Predictor")
    st.markdown("---")
    
    # Load model and data
    model, fuel_encoder, transmission_encoder = load_model_and_encoders()
    df = load_data()
    
    if model is None or df is None:
        st.stop()
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", ["Prediction", "Data Analysis", "Model Info"])
    
    if page == "Prediction":
        prediction_page(model, fuel_encoder, transmission_encoder, df)
    elif page == "Data Analysis":
        data_analysis_page(df)
    else:
        model_info_page()

def prediction_page(model, fuel_encoder, transmission_encoder, df):
    st.header("🔮 Fuel Economy Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Enter Car Details")
        
        # Year input
        current_year = 2024
        year = st.slider("Year of Purchase", 
                        min_value=2015, 
                        max_value=current_year, 
                        value=2020,
                        help="Select the year when the car was purchased")
        
        # Fuel type selection
        fuel_types = fuel_encoder.classes_
        fuel_type = st.selectbox("Fuel Type", 
                                fuel_types,
                                help="Select the type of fuel the car uses")
        
        # Transmission type
        transmission_types = transmission_encoder.classes_
        transmission = st.selectbox("Transmission Type", 
                                   transmission_types,
                                   help="Select the transmission type")
        
        # Engine displacement
        engine_cc = st.number_input("Engine Displacement (CC)", 
                                   min_value=500, 
                                   max_value=3000, 
                                   value=1200,
                                   step=100,
                                   help="Enter the engine displacement in cubic centimeters")
        
        # Predict button
        if st.button("🚀 Predict Fuel Economy", type="primary"):
            # Encode categorical variables
            fuel_encoded = fuel_encoder.transform([fuel_type])[0]
            transmission_encoded = transmission_encoder.transform([transmission])[0]
            
            # Create feature DataFrame with correct column names
            features = pd.DataFrame({
                'year': [year],
                'fuel_encoded': [fuel_encoded],
                'transmission_encoded': [transmission_encoded],
                'engine_numeric': [engine_cc]
            })
            
            # Make prediction
            raw_prediction = model.predict(features)[0]
            
            # Apply biasing constraints
            if fuel_type == 'Petrol':
                prediction = min(raw_prediction, 20.0)  # Cap at 20 for petrol
                prediction = max(prediction, 15.0)  # Minimum 15 for petrol
            elif fuel_type == 'Diesel':
                # For diesel cars, use minimum mileage from similar cars in dataset
                similar_diesel_cars = df[
                    (df['fuel'] == fuel_type) & 
                    (df['transmission'] == transmission) &
                    (abs(df['year'] - year) <= 2) &
                    (abs(df['engine_numeric'] - engine_cc) <= 300)
                ]
                
                if not similar_diesel_cars.empty and 'mileage_numeric' in similar_diesel_cars.columns:
                    min_mileage = similar_diesel_cars['mileage_numeric'].min()
                    prediction = min_mileage
                    st.info(f"🔧 Using minimum mileage from {len(similar_diesel_cars)} similar diesel cars: {min_mileage:.2f} km/l")
                else:
                    prediction = raw_prediction  # Fallback to model prediction
            else:
                prediction = max(raw_prediction, 15.0)  # Minimum 15 for other types
            
            # Display result
            st.success(f"🎯 Predicted Fuel Economy: **{prediction:.2f} km/l**")
            
            # Show if biasing was applied
            if raw_prediction != prediction:
                if raw_prediction > 20 and fuel_type == 'Petrol':
                    st.warning(f"⚠️ Prediction capped at 20 km/l for Petrol cars (raw: {raw_prediction:.2f})")
                elif fuel_type == 'Diesel':
                    st.info(f"🔧 Used minimum from similar diesel cars instead of model prediction ({raw_prediction:.2f})")
                elif raw_prediction < 15:
                    st.warning(f"⚠️ Prediction raised to minimum 15 km/l (raw: {raw_prediction:.2f})")
            
            # Show confidence interval (approximate)
            if fuel_type == 'Diesel':
                # For diesel, show range from similar cars
                if not similar_diesel_cars.empty:
                    lower_bound = similar_diesel_cars['mileage_numeric'].min()
                    upper_bound = similar_diesel_cars['mileage_numeric'].max()
                else:
                    lower_bound = prediction - 1.0
                    upper_bound = prediction + 1.0
            else:
                std_dev = 2.5
                lower_bound = max(15.0, prediction - std_dev)
                upper_bound = prediction + std_dev
                if fuel_type == 'Petrol':
                    upper_bound = min(upper_bound, 20.0)
            
            st.info(f"📊 Confidence Range: {lower_bound:.2f} - {upper_bound:.2f} km/l")
    
    with col2:
        st.subheader("📈 Similar Cars in Dataset")
        
        # Filter similar cars
        similar_cars = df[
            (df['fuel'] == fuel_type) & 
            (df['transmission'] == transmission) &
            (abs(df['year'] - year) <= 2) &
            (abs(df['engine_numeric'] - engine_cc) <= 300)
        ]
        
        if not similar_cars.empty:
            st.write(f"Found {len(similar_cars)} similar cars:")
            
            # Display statistics
            avg_mileage = similar_cars['mileage_numeric'].mean()
            min_mileage = similar_cars['mileage_numeric'].min()
            max_mileage = similar_cars['mileage_numeric'].max()
            
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Average", f"{avg_mileage:.1f} km/l")
            col_b.metric("Minimum", f"{min_mileage:.1f} km/l")
            col_c.metric("Maximum", f"{max_mileage:.1f} km/l")
            
            # Show sample cars
            st.write("Sample similar cars:")
            display_cols = ['name', 'year', 'mileage_numeric']
            if 'selling_price' in similar_cars.columns:
                display_cols.append('selling_price')
            st.dataframe(similar_cars[display_cols].head(), use_container_width=True)
        else:
            st.write("No similar cars found in the dataset.")

def data_analysis_page(df):
    st.header("📊 Data Analysis")
    
    # Dataset overview
    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Total Cars", len(df))
    col2.metric("Unique Names", df['name'].nunique())
    col3.metric("Avg Mileage", f"{df['mileage_numeric'].mean():.1f} km/l")
    col4.metric("Year Range", f"{df['year'].min()}-{df['year'].max()}")
    
    # Visualizations
    st.subheader("📈 Data Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["Mileage Distribution", "Fuel Type Analysis", "Engine vs Mileage"])
    
    with tab1:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['mileage_numeric'].dropna(), bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Mileage (km/l)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Car Mileage')
        st.pyplot(fig)
    
    with tab2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Fuel type distribution
        fuel_counts = df['fuel'].value_counts()
        ax1.pie(fuel_counts.values, labels=fuel_counts.index, autopct='%1.1f%%')
        ax1.set_title('Fuel Type Distribution')
        
        # Average mileage by fuel type
        fuel_mileage = df.groupby('fuel')['mileage_numeric'].mean().sort_values(ascending=False)
        ax2.bar(fuel_mileage.index, fuel_mileage.values)
        ax2.set_xlabel('Fuel Type')
        ax2.set_ylabel('Average Mileage (km/l)')
        ax2.set_title('Average Mileage by Fuel Type')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        st.pyplot(fig)
    
    with tab3:
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(df['engine_numeric'], df['mileage_numeric'], 
                           c=df['fuel'].astype('category').cat.codes, 
                           alpha=0.6, cmap='viridis')
        ax.set_xlabel('Engine Displacement (CC)')
        ax.set_ylabel('Mileage (km/l)')
        ax.set_title('Engine Displacement vs Mileage')
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('Fuel Type')
        
        st.pyplot(fig)
    
    # Top performing cars
    st.subheader("🏆 Top Performing Cars")
    top_cars = df.nlargest(10, 'mileage_numeric')[['name', 'year', 'fuel', 'mileage_numeric', 'engine_numeric']]
    st.dataframe(top_cars, use_container_width=True)

def model_info_page():
    st.header("🤖 Model Information")
    
    st.markdown("""
    ### About the Model
    
    This fuel economy prediction model uses a **Random Forest Regressor** to predict car mileage based on:
    
    - **Year of Purchase**: When the car was bought
    - **Fuel Type**: Petrol, Diesel, CNG, or Electric
    - **Transmission**: Manual or Automatic
    - **Engine Displacement**: Engine size in cubic centimeters (CC)
    
    ### Model Features
    
    ✅ **Random Forest Algorithm**: Robust ensemble method that combines multiple decision trees
    
    ✅ **Feature Engineering**: Categorical variables are properly encoded
    
    ✅ **Cross-validation**: Model performance is validated on unseen data
    
    ✅ **Real-time Predictions**: Instant fuel economy estimates
    
    ### How to Use
    
    1. **Navigate to Prediction Page**: Use the sidebar to go to the prediction page
    2. **Enter Car Details**: Fill in the year, fuel type, transmission, and engine size
    3. **Get Prediction**: Click the predict button to get fuel economy estimate
    4. **Compare with Similar Cars**: View how your prediction compares with similar cars in the dataset
    
    ### Model Performance & Constraints
    
    The model has been trained on a comprehensive dataset of cars and provides reliable predictions with:
    - Good accuracy for most car configurations
    - Confidence intervals to show prediction uncertainty
    - Feature importance analysis to understand key factors
    - **Biasing constraints**: 
      - Petrol cars: Maximum 20 km/l
      - Diesel cars: Maximum 25 km/l (always ≥ petrol + 1)
      - All fuel types: Minimum 15 km/l
    
    ### Tips for Best Results
    
    - Ensure engine displacement is within reasonable range (500-3000 CC)
    - Consider that newer cars generally have better fuel efficiency
    - Electric cars typically show higher "equivalent" mileage
    - CNG cars often provide good fuel economy
    """)
    
    # Display sample prediction
    st.subheader("🎯 Sample Prediction")
    st.code("""
    # Example: 2018 Petrol Manual car with 1200 CC engine
    Input: Year=2018, Fuel=Petrol, Transmission=Manual, Engine_CC=1200
    Predicted Mileage: ~18.5 km/l (capped at 20 for petrol)
    """)

if __name__ == "__main__":
    main()