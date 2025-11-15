"""
Car Fuel Economy Predictor - Setup and Run Script

This script handles the complete setup and execution of the fuel economy prediction system.
It trains the model if needed and launches the Streamlit application.
"""

import os
import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("Requirements installed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"Error installing requirements: {e}")
        return False
    return True

def train_model_if_needed():
    """Train the model if model files don't exist"""
    model_files = ['fuel_economy_model.pkl', 'fuel_type_encoder.pkl', 'transmission_encoder.pkl']
    
    if not all(os.path.exists(f) for f in model_files):
        print("Model files not found. Training model...")
        try:
            subprocess.check_call([sys.executable, "train_model.py"])
            print("Model trained successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error training model: {e}")
            return False
    else:
        print("Model files found!")
    return True

def run_streamlit_app():
    """Launch the Streamlit application"""
    print("Launching Streamlit application...")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "streamlit_app.py"])
    except KeyboardInterrupt:
        print("\nApplication stopped by user")
    except Exception as e:
        print(f"Error running Streamlit app: {e}")

def main():
    """Main execution function"""
    print("Car Fuel Economy Predictor Setup")
    print("=" * 40)
    
    # Generate scraped data if it doesn't exist
    if not os.path.exists('scraped_car_data.csv'):
        print("Scraped data not found. Generating car data...")
        try:
            subprocess.check_call([sys.executable, "scrape_data.py"])
            print("Car data generated successfully!")
        except subprocess.CalledProcessError as e:
            print(f"Error generating car data: {e}")
            return
    
    # Install requirements
    if not install_requirements():
        return
    
    # Train model if needed
    if not train_model_if_needed():
        return
    
    # Run the Streamlit app
    print("\nStarting the web application...")
    print("The app will open in your default web browser.")
    print("If it doesn't open automatically, go to: http://localhost:8501")
    print("\nPress Ctrl+C to stop the application")
    print("=" * 40)
    
    run_streamlit_app()

if __name__ == "__main__":
    main()