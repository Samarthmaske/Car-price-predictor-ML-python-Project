#!/usr/bin/env python3
"""
Car Sales Prediction - Machine Learning Project
===============================================
Predicts car prices using Linear Regression and Random Forest models
based on features like brand, year, mileage, engine size, etc.

Author: Samarth  Maske
Date: December 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ====================================================
# CONFIGURATION
# ====================================================
DATASET_FILE = 'car_sales_data.csv'
TEST_SIZE = 0.2
RANDOM_STATE = 42
PLOT_SIZE = (12, 6)

# ====================================================
# STEP 1: LOAD & EXPLORE DATA
# ====================================================
def load_and_explore_data(filepath):
    """Load dataset and display basic statistics."""
    print("📊 Loading Data...")
    df = pd.read_csv(filepath)
    
    print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumn Names & Types:")
    print(df.dtypes)
    print(f"\nFirst 5 rows:")
    print(df.head())
    print(f"\nMissing Values:")
    print(df.isnull().sum())
    print(f"\nPrice Statistics:")
    print(df['Price_USD'].describe())
    
    return df

# ====================================================
# STEP 2: DATA PREPROCESSING
# ====================================================
def preprocess_data(df):
    """Clean and prepare data for modeling."""
    print("\n🔧 Preprocessing Data...")
    
    # Create a copy
    df_processed = df.copy()
    
    # Encode categorical variables
    label_encoders = {}
    categorical_cols = ['Brand', 'Transmission', 'Fuel_Type']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le
        print(f"✓ Encoded '{col}'")
    
    return df_processed, label_encoders

# ====================================================
# STEP 3: FEATURE ENGINEERING
# ====================================================
def feature_engineering(df):
    """Create new features from existing ones."""
    print("\n⚙️ Feature Engineering...")
    
    df['Car_Age'] = 2024 - df['Year']  # Calculate car age
    df['Price_per_1000km'] = df['Price_USD'] / (df['Mileage_km'] / 1000 + 1)  # Price efficiency
    
    print("✓ Created 'Car_Age' feature")
    print("✓ Created 'Price_per_1000km' feature")
    
    # Drop original Year column (replaced by Car_Age)
    df = df.drop('Year', axis=1)
    
    return df

# ====================================================
# STEP 4: SPLIT & SCALE DATA
# ====================================================
def prepare_training_data(df):
    """Split data and apply scaling."""
    print("\n📂 Splitting Data...")
    
    # Separate features and target
    X = df.drop('Price_USD', axis=1)
    y = df['Price_USD']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    
    print(f"✓ Training set: {X_train.shape[0]} samples")
    print(f"✓ Testing set: {X_test.shape[0]} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Features scaled")
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, X.columns

# ====================================================
# STEP 5: TRAIN MODELS
# ====================================================
def train_models(X_train, X_test, y_train, y_test, X_unscaled_train, X_unscaled_test):
    """Train Linear Regression and Random Forest models."""
    print("\n🤖 Training Models...")
    
    # Model 1: Linear Regression (uses scaled data)
    print("\n--- Linear Regression ---")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    lr_mse = mean_squared_error(y_test, lr_pred)
    lr_rmse = np.sqrt(lr_mse)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_r2 = r2_score(y_test, lr_pred)
    
    print(f"RMSE: ${lr_rmse:,.2f}")
    print(f"MAE: ${lr_mae:,.2f}")
    print(f"R² Score: {lr_r2:.4f} ({lr_r2*100:.2f}%)")
    
    # Model 2: Random Forest (uses unscaled data)
    print("\n--- Random Forest Regressor ---")
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf_model.fit(X_unscaled_train, y_train)
    rf_pred = rf_model.predict(X_unscaled_test)
    rf_mse = mean_squared_error(y_test, rf_pred)
    rf_rmse = np.sqrt(rf_mse)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_r2 = r2_score(y_test, rf_pred)
    
    print(f"RMSE: ${rf_rmse:,.2f}")
    print(f"MAE: ${rf_mae:,.2f}")
    print(f"R² Score: {rf_r2:.4f} ({rf_r2*100:.2f}%)")
    
    models = {
        'Linear Regression': {
            'model': lr_model,
            'predictions': lr_pred,
            'rmse': lr_rmse,
            'mae': lr_mae,
            'r2': lr_r2
        },
        'Random Forest': {
            'model': rf_model,
            'predictions': rf_pred,
            'rmse': rf_rmse,
            'mae': rf_mae,
            'r2': rf_r2
        }
    }
    
    return models, y_test

# ====================================================
# STEP 6: FEATURE IMPORTANCE (Random Forest)
# ====================================================
def plot_feature_importance(rf_model, feature_names):
    """Visualize feature importance from Random Forest."""
    print("\n📈 Feature Importance Analysis...")
    
    importances = rf_model.feature_importances_
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print("\nTop 5 Most Important Features:")
    print(feature_importance_df.head())
    
    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance_df.head(8), x='Importance', y='Feature', palette='viridis')
    plt.title('Top 8 Most Important Features (Random Forest)', fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Plot saved: feature_importance.png")
    
    return feature_importance_df

# ====================================================
# STEP 7: VISUALIZATIONS
# ====================================================
def visualize_results(models, y_test):
    """Create comparison visualizations."""
    print("\n📊 Creating Visualizations...")
    
    # Actual vs Predicted (Linear Regression)
    plt.figure(figsize=PLOT_SIZE)
    plt.scatter(y_test, models['Linear Regression']['predictions'], alpha=0.6, label='Predictions')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title('Linear Regression: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('lr_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Plot saved: lr_actual_vs_predicted.png")
    
    # Actual vs Predicted (Random Forest)
    plt.figure(figsize=PLOT_SIZE)
    plt.scatter(y_test, models['Random Forest']['predictions'], alpha=0.6, color='green', label='Predictions')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.xlabel('Actual Price ($)', fontsize=12)
    plt.ylabel('Predicted Price ($)', fontsize=12)
    plt.title('Random Forest: Actual vs Predicted Prices', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('rf_actual_vs_predicted.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Plot saved: rf_actual_vs_predicted.png")
    
    # Model Comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models_list = list(models.keys())
    rmse_values = [models[m]['rmse'] for m in models_list]
    mae_values = [models[m]['mae'] for m in models_list]
    r2_values = [models[m]['r2'] for m in models_list]
    
    axes[0].bar(models_list, rmse_values, color=['blue', 'green'])
    axes[0].set_title('RMSE Comparison (Lower is Better)', fontweight='bold')
    axes[0].set_ylabel('RMSE ($)')
    
    axes[1].bar(models_list, mae_values, color=['blue', 'green'])
    axes[1].set_title('MAE Comparison (Lower is Better)', fontweight='bold')
    axes[1].set_ylabel('MAE ($)')
    
    axes[2].bar(models_list, r2_values, color=['blue', 'green'])
    axes[2].set_title('R² Score Comparison (Higher is Better)', fontweight='bold')
    axes[2].set_ylabel('R² Score')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ Plot saved: model_comparison.png")

# ====================================================
# STEP 8: MAKE PREDICTIONS ON NEW DATA
# ====================================================
def predict_new_car(model, scaler, feature_names):
    """Predict price for a hypothetical car."""
    print("\n🔮 Predicting Price for New Car...")
    
    # Example new car (unscaled data)
    new_car_data = pd.DataFrame({
        'Brand': [1],  # Encoded: Toyota
        'Mileage_km': [80000],
        'Engine_Size_L': [2.0],
        'Transmission': [0],  # Encoded: Automatic
        'Fuel_Type': [0],  # Encoded: Petrol
        'Num_Owners': [2],
        'Condition_Score': [8.5],
        'Car_Age': [5],
        'Price_per_1000km': [15]
    })
    
    # Scale the input
    new_car_scaled = scaler.transform(new_car_data)
    
    # Predict
    predicted_price = model.predict(new_car_scaled)[0]
    
    print(f"\nNew Car Details:")
    print(f"  Mileage: 80,000 km")
    print(f"  Engine Size: 2.0 L")
    print(f"  Num Owners: 2")
    print(f"  Condition Score: 8.5/10")
    print(f"  Car Age: 5 years")
    print(f"\n💰 Predicted Price: ${predicted_price:,.2f}")
    
    return predicted_price

# ====================================================
# MAIN EXECUTION
# ====================================================
def main():
    """Run the complete pipeline."""
    print("=" * 60)
    print("🚗 CAR SALES PREDICTION - MACHINE LEARNING PROJECT")
    print("=" * 60)
    
    # Step 1: Load data
    df = load_and_explore_data(DATASET_FILE)
    
    # Step 2: Preprocess
    df_processed, label_encoders = preprocess_data(df)
    
    # Step 3: Feature engineering
    df_features = feature_engineering(df_processed)
    
       # Step 4: Prepare training data
    X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names = prepare_training_data(df_features)
    
    # FIX IS HERE: Remove the extra underscores!
    X_train_unscaled, X_test_unscaled, _, _ = train_test_split(
        df_features.drop('Price_USD', axis=1),
        df_features['Price_USD'],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    # Step 5: Train models
    models, y_test_final = train_models(
        X_train_scaled, X_test_scaled, y_train, y_test,
        X_train_unscaled, X_test_unscaled
    )
    
    # Step 6: Feature importance
    plot_feature_importance(models['Random Forest']['model'], feature_names)
    
    # Step 7: Visualizations
    visualize_results(models, y_test_final)
    
    # Step 8: Make predictions
    best_model = models['Random Forest']['model']
    predict_new_car(best_model, scaler, feature_names)
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ PROJECT COMPLETED!")
    print("=" * 60)
    print("\nGenerated Files:")
    print("  - car_sales_data.csv (Dataset)")
    print("  - feature_importance.png")
    print("  - lr_actual_vs_predicted.png")
    print("  - rf_actual_vs_predicted.png")
    print("  - model_comparison.png")

if __name__ == "__main__":
    main()
