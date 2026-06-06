#!/usr/bin/env python
"""
Infosys Stock Market Price Prediction using Machine Learning
Model Training & Evaluation Script - train_model.py

This script processes the downloaded stock market data, engineers features, 
performs hyperparameter tuning, trains multiple regression models and a 
classification model, evaluates them, and exports reports and visualizations.
"""

import os
import sys
import logging
import warnings
import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from colorama import init, Fore, Back, Style
from tabulate import tabulate

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, roc_auc_score

# Initialize colorama
init(autoreset=True)

# Suppress warnings
warnings.filterwarnings('ignore')

# Set plotting style
sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = [12, 6]
plt.rcParams['figure.dpi'] = 300

# Define paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
LOG_DIR = os.path.join(BASE_DIR, "logs")

CSV_PATH = os.path.join(DATA_DIR, "INFY.csv")
LOG_PATH = os.path.join(LOG_DIR, "project.log")

# Create directories
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Configure logging
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Check for XGBoost availability
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
    logging.info("XGBoost is available and will be trained.")
except ImportError:
    XGB_AVAILABLE = False
    logging.warning("XGBoost not installed. Skipping XGBoost model.")

def print_header(title):
    border = "=" * 60
    print(Fore.CYAN + Style.BRIGHT + border)
    print(Fore.YELLOW + Style.BRIGHT + f" {title.upper()} ".center(60, " "))
    print(Fore.CYAN + Style.BRIGHT + border + "\n")

def load_data():
    """Loads dataset from CSV and returns sorted DataFrame."""
    if not os.path.exists(CSV_PATH):
        print(Fore.RED + Style.BRIGHT + f"ERROR: Dataset not found at {os.path.relpath(CSV_PATH, BASE_DIR)}")
        print(Fore.YELLOW + "Please run download_data.py first to fetch dataset.")
        logging.error("Dataset not found during training initialization.")
        sys.exit(1)
        
    df = pd.read_csv(CSV_PATH)
    # Ensure Date column is properly converted and set as index
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    logging.info(f"Successfully loaded {len(df)} rows from dataset.")
    return df

def calculate_risk_metrics(df):
    """Calculates and returns risk metrics: Avg Return, Ann Volatility, Max Drawdown."""
    # Ensure daily return is calculated
    close_pct = df['Close'].pct_change()
    
    avg_return_daily = close_pct.mean()
    avg_return_ann = ((1 + avg_return_daily) ** 252 - 1) * 100
    
    vol_daily = close_pct.std()
    vol_ann = vol_daily * np.sqrt(252) * 100
    
    # Maximum Drawdown calculation
    cumulative_returns = (1 + close_pct.fillna(0)).cumprod()
    running_max = cumulative_returns.cummax()
    drawdown = (cumulative_returns - running_max) / running_max
    max_drawdown = drawdown.min() * 100  # percentage
    
    return {
        "Daily Avg Return (%)": avg_return_daily * 100,
        "Annualized Return (%)": avg_return_ann,
        "Daily Volatility (%)": vol_daily * 100,
        "Annualized Volatility (%)": vol_ann,
        "Maximum Drawdown (%)": max_drawdown
    }

def detect_market_trend(ma50, ma100, ma200):
    """Detects market trend based on moving averages."""
    if ma50 > ma100 > ma200:
        return "BULLISH", Fore.GREEN
    elif ma50 < ma100 < ma200:
        return "BEARISH", Fore.RED
    else:
        return "SIDEWAYS / CONSOLIDATING", Fore.YELLOW

def engineer_features(df):
    """Engineers technical indicators and returns feature list and cleaned DataFrame."""
    # Shift-based indicators
    df['Prev_Close'] = df['Close'].shift(1)
    
    # Moving averages
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA100'] = df['Close'].rolling(window=100).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    
    # Daily returns and volatility
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(window=21).std()
    
    # Operational range features
    df['Price_Range'] = df['High'] - df['Low']
    df['Open_Close_Diff'] = df['Open'] - df['Close']
    
    # Create regression target (Tomorrow's Close)
    df['Target'] = df['Close'].shift(-1)
    
    # Create classification target (Tomorrow's price goes UP = 1, else DOWN = 0)
    df['Target_Class'] = (df['Target'] > df['Close']).astype(int)
    
    # Drop rows containing NaNs created by rolling features and shifts
    cleaned_df = df.dropna().copy()
    
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume', 
        'Prev_Close', 'MA50', 'MA100', 'MA200', 
        'Daily_Return', 'Volatility', 'Price_Range', 'Open_Close_Diff'
    ]
    
    logging.info(f"Feature engineering complete. {len(features)} features created. Remaining rows: {len(cleaned_df)}.")
    return cleaned_df, features

def plot_closing_trend(df):
    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['Close'], color='#1f77b4', label='Closing Price', linewidth=1.5)
    plt.title('Infosys (INFY.NS) Closing Price Trend - 20 Years', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price (₹)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "closing_price.png"), dpi=300)
    plt.close()

def plot_volume_trend(df):
    plt.figure(figsize=(12, 5))
    plt.fill_between(df['Date'], df['Volume'], color='#2ca02c', alpha=0.3, label='Trading Volume')
    plt.plot(df['Date'], df['Volume'], color='#2ca02c', linewidth=0.5, alpha=0.7)
    plt.title('Infosys (INFY.NS) Daily Trading Volume - 20 Years', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Volume', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "volume.png"), dpi=300)
    plt.close()

def plot_moving_averages(df):
    # Plot recent 3 years for visual clarity
    recent_df = df.tail(252 * 3).copy()
    plt.figure(figsize=(12, 6))
    plt.plot(recent_df['Date'], recent_df['Close'], color='black', label='Actual Close', linewidth=1, alpha=0.8)
    plt.plot(recent_df['Date'], recent_df['MA50'], color='orange', label='50-day MA', linewidth=1.2)
    plt.plot(recent_df['Date'], recent_df['MA100'], color='blue', label='100-day MA', linewidth=1.2)
    plt.plot(recent_df['Date'], recent_df['MA200'], color='purple', label='200-day MA', linewidth=1.5)
    plt.title('Infosys (INFY.NS) Moving Averages Comparison (Recent 3 Years)', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price (₹)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "moving_average.png"), dpi=300)
    plt.close()

def plot_correlation_heatmap(df, features):
    plt.figure(figsize=(10, 8))
    corr = df[features].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5, cbar=True)
    plt.title('Technical Indicators Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "heatmap.png"), dpi=300)
    plt.close()

def plot_candlestick_chart(df):
    # Last 6 months (approx 126 trading days)
    data_6m = df.tail(126).copy()
    data_6m = data_6m.reset_index(drop=True)
    
    fig, ax = plt.subplots(figsize=(12, 6), dpi=300)
    
    up_color = '#26a69a'
    down_color = '#ef5350'
    
    for i in range(len(data_6m)):
        row = data_6m.iloc[i]
        color = up_color if row['Close'] >= row['Open'] else down_color
        ax.vlines(i, row['Low'], row['High'], color=color, linewidth=1.2)
        bottom = min(row['Open'], row['Close'])
        height = max(0.1, abs(row['Open'] - row['Close']))
        ax.bar(i, height, bottom=bottom, color=color, width=0.6)
        
    step = max(1, len(data_6m) // 10)
    ax.set_xticks(range(0, len(data_6m), step))
    ax.set_xticklabels([data_6m['Date'].iloc[idx].strftime('%b %d, %Y') for idx in range(0, len(data_6m), step)], rotation=30, ha='right')
    
    ax.set_title("Infosys (INFY.NS) Candlestick Chart - Last 6 Months", fontsize=14, fontweight='bold')
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Price (₹)", fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "candlestick_chart.png"), dpi=300)
    plt.close()

def plot_predictions(y_actual, y_predicted, dates, save_path):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, y_actual, color='black', label='Actual Close', linewidth=1.5)
    plt.plot(dates, y_predicted, color='#e377c2', label='Predicted Close', linewidth=1.2, linestyle='--')
    plt.title('Infosys (INFY.NS) Target Prediction - Actual vs ML Predictions (Test Set)', fontsize=14, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Price (₹)', fontsize=12)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_model_comparison(metrics_dict):
    models = list(metrics_dict.keys())
    rmse = [metrics_dict[m]['RMSE'] for m in models]
    mae = [metrics_dict[m]['MAE'] for m in models]
    r2 = [metrics_dict[m]['R2'] for m in models]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)
    
    # Plot RMSE
    sns.barplot(x=models, y=rmse, ax=axes[0], palette="Blues_r")
    axes[0].set_title('Root Mean Squared Error (RMSE) ↓', fontweight='bold')
    axes[0].set_ylabel('RMSE Value')
    axes[0].tick_params(axis='x', rotation=30)
    
    # Plot MAE
    sns.barplot(x=models, y=mae, ax=axes[1], palette="Oranges_r")
    axes[1].set_title('Mean Absolute Error (MAE) ↓', fontweight='bold')
    axes[1].set_ylabel('MAE Value')
    axes[1].tick_params(axis='x', rotation=30)
    
    # Plot R2
    sns.barplot(x=models, y=r2, ax=axes[2], palette="Greens_r")
    axes[2].set_title('R² Score (Explainable Volatility) ↑', fontweight='bold')
    axes[2].set_ylabel('R² Value')
    axes[2].tick_params(axis='x', rotation=30)
    
    plt.suptitle("Model Evaluation Summary Metrics", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "model_comparison.png"), dpi=300)
    plt.close()

def plot_feature_importance(importances_rf, importances_xgb, feature_names):
    fig, axes = plt.subplots(1, 2 if XGB_AVAILABLE else 1, figsize=(15, 6), dpi=300)
    
    # RF
    indices_rf = np.argsort(importances_rf)[::-1]
    df_rf = pd.DataFrame({
        'Feature': [feature_names[i] for i in indices_rf],
        'Importance': [importances_rf[i] for i in indices_rf]
    })
    
    target_ax_rf = axes[0] if XGB_AVAILABLE else axes
    sns.barplot(x='Importance', y='Feature', data=df_rf, ax=target_ax_rf, palette="viridis")
    target_ax_rf.set_title('Random Forest Regressor Feature Importance', fontweight='bold')
    target_ax_rf.set_xlabel('Relative Importance')
    
    # XGB
    if XGB_AVAILABLE:
        indices_xgb = np.argsort(importances_xgb)[::-1]
        df_xgb = pd.DataFrame({
            'Feature': [feature_names[i] for i in indices_xgb],
            'Importance': [importances_xgb[i] for i in indices_xgb]
        })
        sns.barplot(x='Importance', y='Feature', data=df_xgb, ax=axes[1], palette="plasma")
        axes[1].set_title('XGBoost Regressor Feature Importance', fontweight='bold')
        axes[1].set_xlabel('Relative Importance')
        
    plt.suptitle("Feature Importance Ranking Comparison", fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "feature_importance.png"), dpi=300)
    plt.close()

def recursive_future_forecast(model, scaler, original_df, features, n_days=7):
    """Performs dynamic 7-day recursive forecasting, re-calculating rolling indicators."""
    forecast_results = []
    
    # We take the actual last 200 trading records to enable complete indicator updates
    hist_subset = original_df.tail(220).copy().reset_index(drop=True)
    
    # Dynamic Forecasting loop
    for day in range(1, n_days + 1):
        # Calculate features for the latest row (the 'today' row)
        # Prev_Close: Close of previous day
        hist_subset['Prev_Close'] = hist_subset['Close'].shift(1)
        # MA50, MA100, MA200
        hist_subset['MA50'] = hist_subset['Close'].rolling(window=50).mean()
        hist_subset['MA100'] = hist_subset['Close'].rolling(window=100).mean()
        hist_subset['MA200'] = hist_subset['Close'].rolling(window=200).mean()
        # Daily return and volatility
        hist_subset['Daily_Return'] = hist_subset['Close'].pct_change()
        hist_subset['Volatility'] = hist_subset['Daily_Return'].rolling(window=21).std()
        # Price range and Open_Close diff
        hist_subset['Price_Range'] = hist_subset['High'] - hist_subset['Low']
        hist_subset['Open_Close_Diff'] = hist_subset['Open'] - hist_subset['Close']
        
        # Pull the last row which represents the current 'today' state
        today_row = hist_subset.iloc[-1]
        
        # Build DataFrame with proper feature names to avoid sklearn warnings
        today_features = pd.DataFrame([today_row[features]], columns=features)
        
        # Scale features
        today_scaled = pd.DataFrame(scaler.transform(today_features), columns=features)
        
        # Predict tomorrow's price
        predicted_close = model.predict(today_scaled)[0]
        
        # Generate dummy values for tomorrow's Open, High, Low, Volume
        # In recursive forecasting, we simulate these as equal to predicted_close or scaled variants
        tomorrow_date = today_row['Date'] + datetime.timedelta(days=1)
        # Skip weekends in dates
        while tomorrow_date.weekday() >= 5:
            tomorrow_date += datetime.timedelta(days=1)
            
        # Append tomorrow's state to hist_subset for the next recursion step
        new_row = {
            'Date': tomorrow_date,
            'Open': today_row['Close'], # Simple assumption
            'High': max(today_row['Close'], predicted_close),
            'Low': min(today_row['Close'], predicted_close),
            'Close': predicted_close,
            'Volume': today_row['Volume']  # Keep last volume
        }
        
        hist_subset = pd.concat([hist_subset, pd.DataFrame([new_row])], ignore_index=True)
        forecast_results.append((tomorrow_date, predicted_close))
        
    return pd.DataFrame(forecast_results, columns=['Date', 'Predicted_Close'])

def plot_future_prediction(df, forecast_df):
    plt.figure(figsize=(10, 5))
    recent_actual = df.tail(30).copy()
    plt.plot(recent_actual['Date'], recent_actual['Close'], color='black', marker='o', label='Recent Actual Price')
    plt.plot(forecast_df['Date'], forecast_df['Predicted_Close'], color='red', marker='s', linestyle='--', label='7-Day Recursive Forecast')
    plt.title('Infosys (INFY.NS) 7-Day Recursive Future Price Prediction', fontsize=13, fontweight='bold')
    plt.xlabel('Date', fontsize=11)
    plt.ylabel('Price (₹)', fontsize=11)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, "future_prediction.png"), dpi=300)
    plt.close()

def main():
    print_header("Infosys Stock Market Price Prediction System")
    
    # 1. Load data
    df = load_data()
    
    # 2. Risk analysis metrics
    risk_metrics = calculate_risk_metrics(df)
    
    # 3. Feature engineering
    df_engineered, features = engineer_features(df)
    
    # 4. Generate visualizations of dataset
    print(Fore.CYAN + "Generating historical stock market visualizations...")
    plot_closing_trend(df)
    plot_volume_trend(df)
    plot_moving_averages(df_engineered)
    plot_correlation_heatmap(df_engineered, features)
    plot_candlestick_chart(df)
    print(Fore.GREEN + "SUCCESS: Visualizations exported to: visuals/")
    logging.info("Historical data visualizations saved successfully.")
    
    # 5. Split train-test (Sequential, Time-Series Safe)
    split_idx = int(len(df_engineered) * 0.8)
    train_df = df_engineered.iloc[:split_idx]
    test_df = df_engineered.iloc[split_idx:]
    
    X_train, y_train_reg = train_df[features], train_df['Target']
    X_test, y_test_reg = test_df[features], test_df['Target']
    
    y_train_clf, y_test_clf = train_df['Target_Class'], test_df['Target_Class']
    
    test_dates = test_df['Date'].values
    
    # 6. Scaling (fit on train, transform both)
    scaler = StandardScaler()
    # Save transformed data as dataframes with names
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=features, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=features, index=X_test.index)
    
    # Save Scaler
    scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    logging.info(f"Scaler saved to: {scaler_path}")
    
    # 7. TimeSeriesSplit cross validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    # 8. GridSearchCV Hyperparameter Tuning
    print_header("Hyperparameter Tuning")
    
    # Random Forest Regressor
    print(Fore.BLUE + "Tuning Random Forest Regressor via GridSearchCV...")
    rf_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10]
    }
    rf_base = RandomForestRegressor(random_state=42)
    rf_cv = GridSearchCV(estimator=rf_base, param_grid=rf_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
    rf_cv.fit(X_train_scaled, y_train_reg)
    best_rf_model = rf_cv.best_estimator_
    print(Fore.GREEN + f"Best RF Parameters: {rf_cv.best_params_}")
    print(Fore.GREEN + f"Best RF CV MSE Score: {-rf_cv.best_score_:.4f}")
    
    # XGBoost Regressor
    best_xgb_model = None
    if XGB_AVAILABLE:
        print(Fore.BLUE + "Tuning XGBoost Regressor via GridSearchCV...")
        xgb_grid = {
            'n_estimators': [50, 100],
            'max_depth': [3, 6],
            'learning_rate': [0.05, 0.1]
        }
        xgb_base = xgb.XGBRegressor(random_state=42, objective='reg:squarederror')
        xgb_cv = GridSearchCV(estimator=xgb_base, param_grid=xgb_grid, cv=tscv, scoring='neg_mean_squared_error', n_jobs=-1)
        xgb_cv.fit(X_train_scaled, y_train_reg)
        best_xgb_model = xgb_cv.best_estimator_
        print(Fore.GREEN + f"Best XGB Parameters: {xgb_cv.best_params_}")
        print(Fore.GREEN + f"Best XGB CV MSE Score: {-xgb_cv.best_score_:.4f}")
        
    # 9. Train and Evaluate Models
    print_header("Regression Model Evaluation")
    
    # Base regression models dictionary
    regressors = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest (Tuned)": best_rf_model
    }
    if XGB_AVAILABLE:
        regressors["XGBoost (Tuned)"] = best_xgb_model
        
    # Naive Baseline Model (Tomorrow Close = Today Close)
    # The actual close of X_test serves as the baseline predictions
    baseline_predictions = X_test['Close'].values
    
    # Actual y
    y_actual = y_test_reg.values
    actual_direction = (y_actual > X_test['Close'].values).astype(int)
    
    # Collect results
    results = {}
    
    # Run Baseline
    baseline_rmse = np.sqrt(mean_squared_error(y_actual, baseline_predictions))
    baseline_mae = mean_absolute_error(y_actual, baseline_predictions)
    baseline_r2 = r2_score(y_actual, baseline_predictions)
    # Baseline direction is 0 change, so it's always wrong
    baseline_dir_acc = 0.0
    
    results["Naive Baseline"] = {
        "RMSE": baseline_rmse,
        "MAE": baseline_mae,
        "R2": baseline_r2,
        "Direction Accuracy": baseline_dir_acc
    }
    
    for name, model in regressors.items():
        print(Fore.CYAN + f"Training {name}...")
        model.fit(X_train_scaled, y_train_reg)
        preds = model.predict(X_test_scaled)
        
        # Calculate CV stats for RF and XGB models using cross_val_score like logic or extraction
        cv_scores = []
        if name == "Random Forest (Tuned)":
            cv_scores = np.sqrt(-rf_cv.cv_results_['mean_test_score'])
        elif name == "XGBoost (Tuned)" and XGB_AVAILABLE:
            cv_scores = np.sqrt(-xgb_cv.cv_results_['mean_test_score'])
            
        rmse = np.sqrt(mean_squared_error(y_actual, preds))
        mae = mean_absolute_error(y_actual, preds)
        r2 = r2_score(y_actual, preds)
        
        # Direction accuracy (UP/DOWN)
        pred_direction = (preds > X_test['Close'].values).astype(int)
        dir_acc = accuracy_score(actual_direction, pred_direction) * 100
        
        results[name] = {
            "RMSE": rmse,
            "MAE": mae,
            "R2": r2,
            "Direction Accuracy": dir_acc,
            "CV_Mean": np.mean(cv_scores) if len(cv_scores) > 0 else np.nan,
            "CV_Std": np.std(cv_scores) if len(cv_scores) > 0 else np.nan
        }
        logging.info(f"Model {name} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}, DirAcc: {dir_acc:.2f}%")

    # Display results table
    table_data = []
    for model_name, metrics in results.items():
        table_data.append([
            model_name,
            f"{metrics['RMSE']:.4f}",
            f"{metrics['MAE']:.4f}",
            f"{metrics['R2']:.4f}",
            f"{metrics['Direction Accuracy']:.2f}%"
        ])
    print(tabulate(table_data, headers=[Fore.CYAN + "Model Name", Fore.CYAN + "RMSE (₹) ↓", Fore.CYAN + "MAE (₹) ↓", Fore.CYAN + "R² Score ↑", Fore.CYAN + "Direction Accuracy ↑"], tablefmt="grid"))
    print()

    # Determine best regression model based on R² Score
    best_model_name = None
    best_r2 = -float('inf')
    for name, metrics in results.items():
        if name == "Naive Baseline":
            continue
        if metrics['R2'] > best_r2:
            best_r2 = metrics['R2']
            best_model_name = name
            
    best_reg_model = regressors[best_model_name]
    best_model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    joblib.dump(best_reg_model, best_model_path)
    print(Fore.GREEN + Style.BRIGHT + f"SUCCESS: Best model is '{best_model_name}' with R²: {best_r2:.4f}")
    print(Fore.GREEN + f"Best model saved to: {os.path.relpath(best_model_path, BASE_DIR)}\n")
    logging.info(f"Best model selected: {best_model_name} with R2 {best_r2:.4f}. Saved to {best_model_path}.")
    
    # 10. Secondary Classification Model (predict movement UP/DOWN)
    print_header("Classification Model (Stock Movement)")
    print(Fore.BLUE + "Tuning Random Forest Classifier to predict Tomorrow's Direction (UP/DOWN)...")
    clf_grid = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10]
    }
    clf_base = RandomForestClassifier(random_state=42)
    clf_cv = GridSearchCV(estimator=clf_base, param_grid=clf_grid, cv=tscv, scoring='accuracy', n_jobs=-1)
    clf_cv.fit(X_train_scaled, y_train_clf)
    best_clf_model = clf_cv.best_estimator_
    
    # Evaluate Classifier
    clf_preds = best_clf_model.predict(X_test_scaled)
    clf_probs = best_clf_model.predict_proba(X_test_scaled)[:, 1]
    
    clf_acc = accuracy_score(y_test_clf, clf_preds) * 100
    clf_precision = precision_score(y_test_clf, clf_preds) * 100
    clf_recall = recall_score(y_test_clf, clf_preds) * 100
    clf_roc_auc = roc_auc_score(y_test_clf, clf_probs) * 100
    
    print(Fore.GREEN + f"Best RF Classifier Parameters: {clf_cv.best_params_}")
    print(tabulate([
        ["Accuracy", f"{clf_acc:.2f}%"],
        ["Precision", f"{clf_precision:.2f}%"],
        ["Recall", f"{clf_recall:.2f}%"],
        ["ROC AUC Score", f"{clf_roc_auc:.2f}%"]
    ], headers=[Fore.CYAN + "Classification Metric", Fore.CYAN + "Score"], tablefmt="simple"))
    print()
    
    # Save Classifier
    clf_model_path = os.path.join(MODELS_DIR, "best_classifier.pkl")
    joblib.dump(best_clf_model, clf_model_path)
    logging.info(f"Classifier saved to {clf_model_path}")
    
    # 11. Plot comparison charts
    plot_model_comparison(results)
    
    # 12. Feature Importance Extraction
    importances_rf = best_rf_model.feature_importances_
    importances_xgb = best_xgb_model.feature_importances_ if XGB_AVAILABLE else None
    plot_feature_importance(importances_rf, importances_xgb, features)
    
    # Print Top Features
    indices_rf = np.argsort(importances_rf)[::-1]
    print(Fore.GREEN + Style.BRIGHT + "Top 5 Predictive Features (Random Forest Regressor):")
    for idx, i in enumerate(indices_rf[:5]):
        print(Fore.YELLOW + f"  {idx+1}. {features[i]} (Relative Importance: {importances_rf[i]*100:.2f}%)")
    print()

    # 13. Dynamic 7-day future prediction
    print(Fore.CYAN + "Performing 7-day dynamic recursive future forecasting...")
    forecast_df = recursive_future_forecast(best_reg_model, scaler, df, features, n_days=7)
    plot_future_prediction(df, forecast_df)
    print(Fore.GREEN + "SUCCESS: 7-day recursive forecast complete. Saved graph to: visuals/future_prediction.png")
    
    # Display forecast in terminal
    forecast_table = []
    for i in range(len(forecast_df)):
        forecast_table.append([
            forecast_df['Date'].iloc[i].strftime('%Y-%m-%d (%a)'),
            f"₹ {forecast_df['Predicted_Close'].iloc[i]:.2f}"
        ])
    print(tabulate(forecast_table, headers=[Fore.CYAN + "Forecast Date", Fore.CYAN + "Predicted Close Price"], tablefmt="grid"))
    print(Fore.YELLOW + "\nWARNING: Future predictions are estimations and become less accurate farther into the future.\n")

    # 14. Save report files
    # Report 1: model_results.txt
    results_path = os.path.join(MODELS_DIR, "model_results.txt")
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("INFOSYS STOCK PRICE PREDICTION - MODEL RESULTS SUMMARY\n")
        f.write("="*60 + "\n")
        f.write(f"Generated on: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("REGRESSION PERFORMANCE COMPARISON:\n")
        f.write(tabulate(table_data, headers=["Model Name", "RMSE (Rs)", "MAE (Rs)", "R2 Score", "Direction Accuracy"], tablefmt="grid") + "\n\n")
        
        f.write("CROSS VALIDATION STATISTICS (TIMESERIES SPLIT - 5 SPLITS):\n")
        for m_name, metrics in results.items():
            if m_name in ["Naive Baseline", "Linear Regression", "Decision Tree"]:
                continue
            f.write(f"- {m_name}:\n")
            f.write(f"  * Mean CV RMSE Score: {metrics.get('CV_Mean', np.nan):.4f} Rs\n")
            f.write(f"  * CV RMSE Std Dev: {metrics.get('CV_Std', np.nan):.4f} Rs\n")
        f.write("\n")
        
        f.write("CLASSIFICATION MODEL PERFORMANCE (RF Classifier):\n")
        f.write(f"- Directional Accuracy: {clf_acc:.2f}%\n")
        f.write(f"- Precision Score: {clf_precision:.2f}%\n")
        f.write(f"- Recall Score: {clf_recall:.2f}%\n")
        f.write(f"- ROC AUC Score: {clf_roc_auc:.2f}%\n\n")
        
        f.write("RISK METRICS ANALYSIS:\n")
        for k, v in risk_metrics.items():
            f.write(f"- {k}: {v:.4f}\n")
        f.write("\n")
        
        f.write(f"SELECTED BEST MODEL: {best_model_name}\n")
        
    print(Fore.GREEN + f"SUCCESS: Metrics report written to: {os.path.relpath(results_path, BASE_DIR)}")

    # Report 2: model_interpretation.txt
    interpretation_path = os.path.join(MODELS_DIR, "model_interpretation.txt")
    
    # Get latest MAs to print trend
    last_row = df_engineered.iloc[-1]
    trend_lbl, _ = detect_market_trend(last_row['MA50'], last_row['MA100'], last_row['MA200'])
    
    with open(interpretation_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("INFOSYS STOCK PRICE PREDICTION - MODEL INTERPRETATION\n")
        f.write("="*60 + "\n")
        f.write(f"Market Trend Context at Training Time: {trend_lbl}\n\n")
        
        f.write("1. FEATURE IMPORTANCE ANALYSIS:\n")
        f.write(f"The most important features for predicting tomorrow's closing price are:\n")
        for idx, i in enumerate(indices_rf):
            f.write(f"  - {features[i]}: {importances_rf[i]*100:.2f}%\n")
        f.write("\n")
        
        f.write("EXPLANATION OF TECHNICAL INDICATORS:\n")
        f.write("- Prev_Close, Open, Close: Standard price metrics have high correlation because stock prices exhibit short-term momentum. Tomorrow's price is highly anchored to today's price.\n")
        f.write("- MA50, MA100, MA200: Long-term moving averages capture macro trends. They smooth out high-frequency noise and act as support/resistance indicators.\n")
        f.write("- Volatility (21-day rolling std): Represents recent uncertainty. A wider price dispersion suggests larger price swings, making predictions less accurate and wider confidence ranges necessary.\n")
        f.write("- Daily_Return: Measures short term momentum (overbought/oversold states).\n\n")
        
        f.write("2. WHY THE BEST MODEL PERFORMED WELL:\n")
        f.write(f"The selected model is {best_model_name}.\n")
        if "Forest" in best_model_name or "XGBoost" in best_model_name:
            f.write("- Ensemble methods reduce overfitting by averaging trees or boosting weak learners.\n")
            f.write("- Non-linear relationships between volatility, volume, and returns are easily mapped compared to linear models.\n")
        else:
            f.write("- Linear Regression acts as a robust baseline that performs well when the trend remains highly linear and highly autocorrelated.\n")
        f.write("\n")
        
        f.write("3. THE CHALLENGES OF STOCK FORECASTING:\n")
        f.write("- Market Efficiency: Stock prices react to new public information (earnings reports, macro policy, geopolitical events) instantly. Historical prices cannot fully capture future sentiment changes.\n")
        f.write("- High Noise-to-Signal Ratio: Short-term stock fluctuations are highly random (Brownian motion components). Moving averages filter some noise, but residual volatility is high.\n")
        f.write("- Overfitting Risk: Time-series data is highly correlated. Random splits cause severe leakage, which we avoided by using TimeSeriesSplit and sequential splits. However, models can still fail during black-swan events (e.g. Covid crash, recessions).\n")
        
    print(Fore.GREEN + f"SUCCESS: Interpretation report written to: {os.path.relpath(interpretation_path, BASE_DIR)}")
    
    # Print market trend
    print_header("Current Market Trend")
    print(Fore.CYAN + "Latest Moving Averages (Close Prices):")
    print(f"  MA50:  ₹ {last_row['MA50']:.2f}")
    print(f"  MA100: ₹ {last_row['MA100']:.2f}")
    print(f"  MA200: ₹ {last_row['MA200']:.2f}")
    print(f"Overall Market Trend: {trend_lbl}\n")

    # Plot predictions on Test Set for visualization
    test_preds = best_reg_model.predict(X_test_scaled)
    # Plot recent 100 days of testing set for readability
    plot_predictions(y_actual[-100:], test_preds[-100:], test_dates[-100:], os.path.join(VISUALS_DIR, "prediction_graph.png"))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(Fore.RED + f"FATAL ERROR during training pipeline: {e}")
        logging.error(f"FATAL ERROR in train_model.py: {e}\n{traceback.format_exc()}")
        sys.exit(1)
