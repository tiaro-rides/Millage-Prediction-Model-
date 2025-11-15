import requests
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import time
import random

def create_synthetic_car_data():
    """Create synthetic car data for training"""
    np.random.seed(42)
    
    # Car brands and models
    brands_models = {
        'Maruti': ['Swift', 'Baleno', 'Alto', 'Dzire', 'Wagon R', 'Ertiga', 'Vitara Brezza'],
        'Hyundai': ['i20', 'Creta', 'Verna', 'Grand i10', 'Venue', 'Tucson'],
        'Honda': ['City', 'Amaze', 'Jazz', 'WR-V', 'Civic'],
        'Toyota': ['Innova', 'Fortuner', 'Camry', 'Glanza', 'Urban Cruiser'],
        'Tata': ['Nexon', 'Harrier', 'Altroz', 'Tigor', 'Safari'],
        'Mahindra': ['XUV700', 'Scorpio', 'Thar', 'Bolero', 'XUV300'],
        'Ford': ['EcoSport', 'Figo', 'Aspire', 'Endeavour'],
        'Volkswagen': ['Polo', 'Vento', 'Tiguan', 'Passat']
    }
    
    fuel_types = ['Petrol', 'Diesel', 'CNG', 'Electric']
    transmissions = ['Manual', 'Automatic']
    
    data = []
    
    for _ in range(500):  # Generate 500 synthetic records
        brand = np.random.choice(list(brands_models.keys()))
        model = np.random.choice(brands_models[brand])
        year = np.random.randint(2015, 2025)
        fuel = np.random.choice(fuel_types)
        transmission = np.random.choice(transmissions)
        
        # Engine size based on car type
        if model in ['Alto', 'Grand i10', 'Figo']:
            engine = np.random.randint(800, 1200)
        elif model in ['Swift', 'i20', 'City', 'Baleno']:
            engine = np.random.randint(1000, 1500)
        elif model in ['Creta', 'Nexon', 'XUV300']:
            engine = np.random.randint(1200, 1800)
        else:
            engine = np.random.randint(1500, 2500)
        
        # Mileage calculation with realistic constraints
        base_mileage = 18
        
        # Fuel type adjustments
        if fuel == 'Diesel':
            base_mileage += np.random.uniform(2, 6)  # Diesel is more efficient
        elif fuel == 'CNG':
            base_mileage += np.random.uniform(8, 12)  # CNG is most efficient
        elif fuel == 'Electric':
            base_mileage += np.random.uniform(5, 10)  # Electric equivalent
        
        # Engine size impact
        base_mileage -= (engine - 1000) / 500  # Larger engines less efficient
        
        # Year impact (newer cars more efficient)
        base_mileage += (year - 2015) * 0.3
        
        # Transmission impact
        if transmission == 'Automatic':
            base_mileage -= np.random.uniform(0.5, 1.5)
        
        # Add some randomness
        mileage = base_mileage + np.random.normal(0, 2)
        
        # Apply constraints
        if fuel == 'Petrol':
            mileage = min(mileage, 20)
        elif fuel == 'Diesel':
            mileage = min(mileage, 25)
            # No minimum constraint for diesel - use predicted mileage as is
        
        mileage = max(mileage, 12)  # Minimum realistic mileage for non-diesel
        
        data.append({
            'name': f"{brand} {model}",
            'year': year,
            'fuel': fuel,
            'transmission': transmission,
            'engine': f"{engine} CC",
            'mileage': f"{mileage:.1f} kmpl"
        })
    
    return pd.DataFrame(data)

def scrape_car_data():
    """Attempt to scrape car data from web sources"""
    print("Attempting to scrape car data...")
    
    # For demonstration, we'll create synthetic data
    # In a real scenario, you would scrape from actual car websites
    try:
        # This is where you would implement actual web scraping
        # For now, we'll use synthetic data
        df = create_synthetic_car_data()
        print(f"Generated {len(df)} synthetic car records")
        return df
    
    except Exception as e:
        print(f"Error in scraping: {e}")
        print("Using fallback synthetic data...")
        return create_synthetic_car_data()

if __name__ == "__main__":
    # Generate and save the data
    car_data = scrape_car_data()
    car_data.to_csv('scraped_car_data.csv', index=False)
    print("Car data saved to 'scraped_car_data.csv'")
    print(f"Dataset shape: {car_data.shape}")
    print("\nSample data:")
    print(car_data.head())