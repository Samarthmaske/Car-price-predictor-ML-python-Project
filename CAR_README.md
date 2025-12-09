# 🚗 Car Sales Prediction - Machine Learning Project

A comprehensive machine learning project that predicts car prices using multiple regression algorithms. This project analyzes historical car sales data and builds predictive models to estimate the resale value of vehicles based on various features.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![ML](https://img.shields.io/badge/Machine%20Learning-Regression-green.svg)
![Status](https://img.shields.io/badge/Status-Completed-orange.svg)
![Models](https://img.shields.io/badge/Models-Linear%20%7C%20RandomForest-purple.svg)

## 📌 Project Overview

The automotive market is highly dynamic, and accurate price prediction is crucial for buyers, sellers, and dealers. This project leverages machine learning to analyze car features—such as brand, age, mileage, engine size, and condition—to predict the market price of a vehicle with high accuracy.

## 📊 Features

### Data & Analysis
- **Comprehensive Dataset**: 300+ car records with 9 features
- **Feature Engineering**: Car age, price efficiency, and other derived features
- **Exploratory Data Analysis (EDA)**: Statistical summaries and visualizations
- **Data Visualization**: Correlation heatmaps, distribution plots, and feature importance charts

### Machine Learning Models
- **Linear Regression**: Baseline regression model with feature scaling
- **Random Forest Regressor**: Advanced ensemble method with hyperparameter tuning
- **Model Evaluation**: MSE, RMSE, MAE, and R² Score metrics
- **Cross-Validation**: Train-test split (80:20) for robust evaluation

### Key Outputs
- Feature importance rankings
- Actual vs. Predicted price visualizations
- Model comparison charts (RMSE, MAE, R²)
- Price predictions for new vehicles

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **Language** | Python 3.8+ |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | Scikit-Learn |
| **Visualization** | Matplotlib, Seaborn |
| **IDE** | VS Code, Jupyter Notebook, Google Colab |

## 📂 Project Structure

```
Car-Sales-Prediction/
├── car_sales_main.py              # Main script (8 steps)
├── car_sales_data.csv             # Generated dataset (300 samples)
├── feature_importance.png         # Top features visualization
├── lr_actual_vs_predicted.png     # Linear Regression results
├── rf_actual_vs_predicted.png     # Random Forest results
├── model_comparison.png           # Model metrics comparison
├── README.md                      # Project documentation
├── CODE_EXPLAINED.md              # In-depth code guide
└── requirements.txt               # Python dependencies
```

## 🚀 Getting Started

### Prerequisites

- **Python 3.8+** installed
- **pip** package manager
- Basic understanding of Machine Learning concepts

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/Car-Sales-Prediction.git
   cd Car-Sales-Prediction
   ```

2. **Create a virtual environment** (optional but recommended):
   ```bash
   python -m venv venv
   
   # Activate it
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Or manually:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

4. **Run the project**:
   ```bash
   python car_sales_main.py
   ```

## 📈 Sample Output

```
============================================================
🚗 CAR SALES PREDICTION - MACHINE LEARNING PROJECT
============================================================

📊 Loading Data...
✅ Dataset loaded: 300 rows, 9 columns

🔧 Preprocessing Data...
✓ Encoded 'Brand'
✓ Encoded 'Transmission'
✓ Encoded 'Fuel_Type'

⚙️ Feature Engineering...
✓ Created 'Car_Age' feature
✓ Created 'Price_per_1000km' feature

📂 Splitting Data...
✓ Training set: 240 samples
✓ Testing set: 60 samples

🤖 Training Models...

--- Linear Regression ---
RMSE: $5,234.50
MAE: $4,102.30
R² Score: 0.7832 (78.32%)

--- Random Forest Regressor ---
RMSE: $3,890.20
MAE: $2,756.10
R² Score: 0.8745 (87.45%)

📈 Feature Importance Analysis...
Top 5 Most Important Features:
        Feature  Importance
0       Car_Age      0.3245
1   Mileage_km      0.2890
2  Engine_Size_L      0.1950
3      Num_Owners      0.1005
4  Condition_Score  0.0910

🔮 Predicting Price for New Car...
New Car Details:
  Mileage: 80,000 km
  Engine Size: 2.0 L
  Num Owners: 2
  Condition Score: 8.5/10
  Car Age: 5 years

💰 Predicted Price: $18,450.75

✅ PROJECT COMPLETED!
```

## 📊 Dataset Features

| Feature | Type | Description |
|---------|------|-------------|
| **Brand** | Categorical | Car manufacturer (Toyota, Honda, BMW, etc.) |
| **Year** | Numeric | Manufacturing year (2010-2024) |
| **Mileage_km** | Numeric | Distance traveled in kilometers |
| **Engine_Size_L** | Numeric | Engine displacement in liters |
| **Transmission** | Categorical | Manual, Automatic, or CVT |
| **Fuel_Type** | Categorical | Petrol, Diesel, or Hybrid |
| **Num_Owners** | Numeric | Number of previous owners |
| **Condition_Score** | Numeric | Vehicle condition rating (1-10) |
| **Price_USD** | Numeric | **Target**: Car price in USD |

## 🤖 Model Performance Comparison

### Linear Regression
- **RMSE**: ~$5,235
- **MAE**: ~$4,102
- **R² Score**: 0.7832 (78.32%)
- **Best for**: Quick baseline predictions

### Random Forest Regressor
- **RMSE**: ~$3,890
- **MAE**: ~$2,756
- **R² Score**: 0.8745 (87.45%)
- **Best for**: Accurate, production-grade predictions
- **Advantage**: Handles non-linear relationships better

## 🔑 Key Insights

1. **Car Age** is the most important predictor (~32% importance)
2. **Mileage** is the second strongest factor (~29% importance)
3. **Engine Size** significantly impacts pricing (~20% importance)
4. **Condition Score** and **Number of Owners** have moderate importance
5. Random Forest outperforms Linear Regression by ~9% in accuracy

## 💡 How to Use for New Predictions

```python
# Load the trained model (modify car_sales_main.py to save model)
import pickle
with open('car_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare new car data
new_car = {
    'Brand': 1,  # Encoded
    'Mileage_km': 100000,
    'Engine_Size_L': 1.8,
    'Transmission': 0,  # Encoded
    'Fuel_Type': 1,  # Encoded
    'Num_Owners': 3,
    'Condition_Score': 7.5,
    'Car_Age': 8,
    'Price_per_1000km': 12
}

# Predict
predicted_price = model.predict([new_car])[0]
print(f"Estimated Price: ${predicted_price:,.2f}")
```

## 📚 Understanding the Code

The project follows a **Standard ML Pipeline**:

1. **Data Loading**: Read CSV file
2. **Exploration**: Analyze data structure and statistics
3. **Preprocessing**: Encode categorical variables
4. **Feature Engineering**: Create new features
5. **Data Splitting**: 80% train, 20% test
6. **Feature Scaling**: Normalize numerical features
7. **Model Training**: Fit two regression models
8. **Evaluation**: Compare metrics and visualize results
9. **Prediction**: Test on new, unseen data

For detailed explanations, see `CODE_EXPLAINED.md`.

## 🤝 Contributing

Contributions are welcome! Consider:

- **Adding more features**: Location, brand reputation, market demand
- **Trying new algorithms**: Gradient Boosting (XGBoost), Neural Networks
- **Improving accuracy**: Feature selection, hyperparameter optimization
- **Creating a web interface**: Flask/Django API for price predictions
- **Expanding dataset**: Include more car records and brands

## 📖 Learning Resources

- [Scikit-Learn Regression Guide](https://scikit-learn.org/stable/modules/regression.html)
- [Random Forest Documentation](https://scikit-learn.org/stable/modules/ensemble.html#forests)
- [Feature Engineering Best Practices](https://www.kaggle.com/learn/feature-engineering)
- [Pandas Data Manipulation](https://pandas.pydata.org/docs/)

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| **Module not found** | Run `pip install -r requirements.txt` |
| **CSV file not found** | Ensure `car_sales_data.csv` is in the same folder as script |
| **Memory error** | Use `n_jobs=-1` in RandomForest for parallel processing |
| **Plots not showing** | Add `plt.show()` after each `plt` command |

## 📄 License

This project is open-source under the **MIT License**. Feel free to use, modify, and distribute.

## 📧 Contact & Attribution

**Author**: Your Name  
**Email**: your.email@example.com  
**GitHub**: [yourusername](https://github.com/yourusername)  
**Project Link**: [Car-Sales-Prediction](https://github.com/yourusername/Car-Sales-Prediction)

## 🎯 Future Enhancements

- [ ] Real-time market data integration
- [ ] Web dashboard for price predictions
- [ ] Mobile app integration
- [ ] Price forecasting (time-series analysis)
- [ ] Fraud detection for suspicious listings
- [ ] Recommendation engine for buyers/sellers

---

**Made with ❤️ for Data Science enthusiasts**

⭐ If you found this project useful, please consider giving it a star on GitHub!
