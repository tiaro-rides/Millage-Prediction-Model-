import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_preprocess_data():
    """Load and preprocess the car dataset"""
    # Try to load scraped data first, fallback to original dataset
    try:
        df = pd.read_csv('scraped_car_data.csv')
        print("Using scraped car data")
    except FileNotFoundError:
        print("Scraped data not found, generating new data...")
        from scrape_data import scrape_car_data
        df = scrape_car_data()
        df.to_csv('scraped_car_data.csv', index=False)
    
    # Extract numeric values from mileage and engine columns
    df['mileage_numeric'] = df['mileage'].str.extract(r'(\d+\.?\d*)').astype(float)
    df['engine_numeric'] = df['engine'].str.extract(r'(\d+)').astype(float)
    
    # Select relevant features for fuel economy prediction (removed km_driven)
    features = ['year', 'fuel', 'transmission', 'engine_numeric']
    target = 'mileage_numeric'
    
    # Create a clean dataset with selected features
    model_data = df[features + [target]].copy()
    
    # Remove any rows with missing values
    model_data = model_data.dropna()
    
    # Encode categorical variables
    le_fuel = LabelEncoder()
    le_transmission = LabelEncoder()
    
    model_data['fuel_encoded'] = le_fuel.fit_transform(model_data['fuel'])
    model_data['transmission_encoded'] = le_transmission.fit_transform(model_data['transmission'])
    
    # Save encoders for later use
    joblib.dump(le_fuel, 'fuel_type_encoder.pkl')
    joblib.dump(le_transmission, 'transmission_encoder.pkl')
    
    # Prepare features and target
    X = model_data[['year', 'fuel_encoded', 'transmission_encoded', 'engine_numeric']]
    y = model_data[target]
    
    return X, y, le_fuel, le_transmission

def apply_fuel_biasing(X, predictions, fuel_encoder):
    """Apply biasing to ensure diesel > petrol for same parameters"""
    biased_predictions = predictions.copy()
    X_array = X.values if hasattr(X, 'values') else X
    
    # Get fuel type indices
    petrol_idx = np.where(fuel_encoder.classes_ == 'Petrol')[0][0] if 'Petrol' in fuel_encoder.classes_ else -1
    diesel_idx = np.where(fuel_encoder.classes_ == 'Diesel')[0][0] if 'Diesel' in fuel_encoder.classes_ else -1
    
    if petrol_idx >= 0 and diesel_idx >= 0:
        # Find petrol and diesel cars
        petrol_mask = X_array[:, 1] == petrol_idx  # fuel_encoded is at index 1
        diesel_mask = X_array[:, 1] == diesel_idx
        
        # Apply constraints
        biased_predictions[petrol_mask] = np.minimum(biased_predictions[petrol_mask], 20.0)
        # No cap for diesel - use predicted values as is
        
        # Ensure diesel >= petrol + 1 for similar cars
        for i in range(len(X_array)):
            if petrol_mask[i]:
                # Find similar diesel cars (same year, transmission, similar engine)
                similar_diesel = (
                    diesel_mask & 
                    (X_array[:, 0] == X_array[i, 0]) &  # same year
                    (X_array[:, 2] == X_array[i, 2]) &  # same transmission
                    (np.abs(X_array[:, 3] - X_array[i, 3]) <= 200)  # similar engine
                )
                
                if np.any(similar_diesel):
                    diesel_indices = np.where(similar_diesel)[0]
                    for j in diesel_indices:
                        if biased_predictions[j] <= biased_predictions[i]:
                            biased_predictions[j] = biased_predictions[i] + 1.0
    
    # Apply global constraints (except for diesel)
    if petrol_idx >= 0:
        petrol_mask = X_array[:, 1] == petrol_idx
        biased_predictions[petrol_mask] = np.maximum(biased_predictions[petrol_mask], 15.0)
    
    # Apply minimum to non-petrol, non-diesel cars
    other_mask = True
    if petrol_idx >= 0:
        other_mask = other_mask & (X_array[:, 1] != petrol_idx)
    if diesel_idx >= 0:
        other_mask = other_mask & (X_array[:, 1] != diesel_idx)
    
    if isinstance(other_mask, np.ndarray) and np.any(other_mask):
        biased_predictions[other_mask] = np.maximum(biased_predictions[other_mask], 15.0)
    
    return biased_predictions

def train_model():
    """Train the fuel economy prediction model"""
    print("Loading and preprocessing data...")
    X, y, le_fuel, le_transmission = load_and_preprocess_data()
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Random Forest model
    print("Training Random Forest model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred_raw = model.predict(X_test)
    
    # Apply fuel type biasing to ensure diesel > petrol
    y_pred = apply_fuel_biasing(X_test, y_pred_raw, le_fuel)
    
    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"Root Mean Square Error: {rmse:.2f}")
    print(f"R² Score: {r2:.3f}")
    
    # Feature importance
    feature_names = ['Year', 'Fuel_Type', 'Transmission', 'Engine_CC']
    importance = model.feature_importances_
    
    print(f"\nFeature Importance:")
    for name, imp in zip(feature_names, importance):
        print(f"{name}: {imp:.3f}")
    
    # Save the model
    joblib.dump(model, 'fuel_economy_model.pkl')
    print("\nModel saved as 'fuel_economy_model.pkl'")
    
    # Create visualization
    plt.figure(figsize=(12, 4))
    
    # Feature importance plot
    plt.subplot(1, 2, 1)
    plt.bar(feature_names, importance)
    plt.title('Feature Importance')
    plt.xticks(rotation=45)
    
    # Actual vs Predicted plot
    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Mileage')
    plt.ylabel('Predicted Mileage')
    plt.title('Actual vs Predicted Mileage')
    
    plt.tight_layout()
    plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return model, le_fuel, le_transmission

if __name__ == "__main__":
    model, le_fuel, le_transmission = train_model()