# 🚗 Car Fuel Economy Predictor

A machine learning application that predicts car fuel economy (mileage) based on car specifications using a Random Forest model with an interactive Streamlit frontend.

## 📋 Features

- **ML Model**: Random Forest Regressor trained on Indian car dataset
- **Interactive Web App**: User-friendly Streamlit interface
- **Real-time Predictions**: Instant fuel economy estimates
- **Data Analysis**: Comprehensive dataset visualization and insights
- **Similar Car Comparison**: Compare predictions with similar cars in dataset

## 🎯 Prediction Inputs

The model predicts fuel economy based on:
- **Year of Purchase** (2015-2024)
- **Fuel Type** (Petrol, Diesel, CNG, Electric)
- **Transmission Type** (Manual, Automatic)
- **Engine Displacement** (CC)

## 🌐 Data Source

The model uses **synthetic car data** generated to simulate realistic fuel economy patterns:
- 500+ car records with realistic mileage calculations
- Multiple brands: Maruti, Honda, Hyundai, Toyota, Tata, Mahindra, etc.
- Fuel type constraints: Diesel cars always have higher mileage than Petrol cars

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)
```bash
python run_app.py
```

This script will:
1. Install all required packages
2. Train the ML model (if not already trained)
3. Launch the Streamlit web application

### Option 2: Manual Setup

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the Model**
   ```bash
   python train_model.py
   ```

3. **Run the Web App**
   ```bash
   streamlit run streamlit_app.py
   ```

## 📁 Project Structure

```
ml model/
├── scraped_car_data.csv       # Generated dataset file
├── scrape_data.py            # Data generation script
├── requirements.txt           # Python dependencies
├── train_model.py            # Model training script
├── streamlit_app.py          # Web application
├── run_app.py               # Automated setup script
├── README.md                # This file
├── fuel_economy_model.pkl   # Trained model (generated)
├── fuel_type_encoder.pkl    # Fuel type encoder (generated)
├── transmission_encoder.pkl # Transmission encoder (generated)
└── model_performance.png    # Model performance visualization (generated)
```

## 🔧 Technical Details

### Machine Learning Model
- **Algorithm**: Random Forest Regressor
- **Features**: Year, Fuel Type (encoded), Transmission (encoded), Engine CC
- **Target**: Mileage (km/l)
- **Performance**: Evaluated using MAE, RMSE, and R² score

### Web Application
- **Framework**: Streamlit
- **Pages**: 
  - Prediction: Interactive fuel economy prediction
  - Data Analysis: Dataset insights and visualizations
  - Model Info: Technical details and usage guide

### Data Processing
- Categorical encoding for fuel type and transmission
- Feature scaling and validation
- Missing value handling

## 📊 Model Performance

The model provides:
- Mean Absolute Error (MAE) for prediction accuracy
- Root Mean Square Error (RMSE) for error magnitude
- R² Score for model fit quality
- Feature importance analysis

## 🎨 Web Interface Features

### Prediction Page
- Interactive input controls
- Real-time prediction results
- Confidence intervals
- Similar car comparisons

### Data Analysis Page
- Dataset overview statistics
- Mileage distribution visualization
- Fuel type analysis
- Engine displacement vs mileage correlation
- Top performing cars list

### Model Information Page
- Technical documentation
- Usage instructions
- Performance metrics
- Sample predictions

## 📈 Usage Examples

### Example 1: Efficient City Car
- Year: 2022
- Fuel Type: CNG
- Transmission: Manual
- Engine CC: 1000
- **Predicted Mileage**: ~25-28 km/l

### Example 2: Performance Car
- Year: 2023
- Fuel Type: Petrol
- Transmission: Automatic
- Engine CC: 2000
- **Predicted Mileage**: ~12-15 km/l

### Example 3: Electric Vehicle
- Year: 2024
- Fuel Type: Electric
- Transmission: Automatic
- Engine CC: 1200
- **Predicted Mileage**: ~20-25 km/l equivalent

## 🔍 Dataset Information

The model is trained on a synthetic dataset containing:
- **500+ car records**
- **Multiple brands**: Maruti, Honda, Hyundai, Toyota, Tata, Mahindra, Ford, Volkswagen
- **Various fuel types**: Petrol, Diesel, CNG, Electric
- **Year range**: 2015-2024
- **Engine sizes**: 800-2500 CC

## 🛠️ Requirements

- Python 3.7+
- streamlit==1.28.1
- pandas==2.0.3
- numpy==1.24.3
- scikit-learn==1.3.0
- matplotlib==3.7.2
- seaborn==0.12.2
- joblib==1.3.2

## 🚨 Troubleshooting

### Common Issues

1. **Dataset not found**
   - The system will automatically generate synthetic car data
   - Run `python scrape_data.py` manually if needed

2. **Model files missing**
   - Run `python train_model.py` to generate model files

3. **Package installation errors**
   - Update pip: `pip install --upgrade pip`
   - Use virtual environment for clean installation

4. **Streamlit not opening**
   - Check if port 8501 is available
   - Manually navigate to `http://localhost:8501`

### Performance Tips

- For better predictions, ensure input values are within reasonable ranges
- The model works best for cars similar to those in the training dataset
- Consider multiple predictions for different configurations

## 📝 License

This project is for educational and demonstration purposes. The dataset and model are based on publicly available car specifications.

## 🤝 Contributing

Feel free to contribute by:
- Adding more car data
- Improving model accuracy
- Enhancing the web interface
- Adding new features

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review the model information page in the web app
3. Ensure all requirements are properly installed