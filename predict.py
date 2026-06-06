#!/usr/bin/env python
"""
Infosys Stock Market Price Prediction using Machine Learning
Interactive Prediction Script - predict.py

This script loads the best regression model, the classification model, and the scaler.
It automatically reads the historical dataset to compute rolling technical indicators.
It then prompts the user for today's market details, validates the input, and predicts
tomorrow's closing price, price trend, direction probability, and confidence interval.
"""

import os
import sys
import logging
import datetime
import numpy as np
import pandas as pd
import joblib
from colorama import init, Fore, Back, Style
from tabulate import tabulate

# Initialize Colorama
init(autoreset=True)

# Define paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREDS_DIR = os.path.join(BASE_DIR, "predictions")
LOG_DIR = os.path.join(BASE_DIR, "logs")

CSV_PATH = os.path.join(DATA_DIR, "INFY.csv")
REG_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
CLF_MODEL_PATH = os.path.join(MODELS_DIR, "best_classifier.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
HISTORY_PATH = os.path.join(PREDS_DIR, "prediction_history.csv")
LOG_PATH = os.path.join(LOG_DIR, "project.log")

# Configure Logging
os.makedirs(PREDS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def print_header(title):
    border = "=" * 60
    print(Fore.CYAN + Style.BRIGHT + border)
    print(Fore.YELLOW + Style.BRIGHT + f" {title.upper()} ".center(60, " "))
    print(Fore.CYAN + Style.BRIGHT + border + "\n")

def load_ml_assets():
    """Loads scaler, regressor and classifier models from models directory."""
    if not (os.path.exists(REG_MODEL_PATH) and os.path.exists(CLF_MODEL_PATH) and os.path.exists(SCALER_PATH)):
        print(Fore.RED + Style.BRIGHT + "ERROR: Model files or Scaler not found in 'models/' directory.")
        print(Fore.YELLOW + "Please run train_model.py first to train and serialize the models.")
        logging.error("Model files or scaler not found during prediction script startup.")
        sys.exit(1)
        
    try:
        regressor = joblib.load(REG_MODEL_PATH)
        classifier = joblib.load(CLF_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        logging.info("Successfully loaded model and scaler assets.")
        return regressor, classifier, scaler
    except Exception as e:
        print(Fore.RED + Style.BRIGHT + f"ERROR: Failed to load models or scaler: {e}")
        logging.error(f"Failed to load model assets: {e}")
        sys.exit(1)

def load_historical_context():
    """Loads historical context from CSV to calculate indicators for user inputs."""
    if not os.path.exists(CSV_PATH):
        print(Fore.RED + Style.BRIGHT + f"ERROR: CSV data file not found at {CSV_PATH}")
        print(Fore.YELLOW + "Please run download_data.py first to fetch dataset.")
        logging.error("Historical data file not found during prediction context initialization.")
        sys.exit(1)
        
    try:
        df = pd.read_csv(CSV_PATH)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        # We only need the last 220 rows to calculate MA200 and Volatility (window=21)
        df_subset = df.tail(220).copy().reset_index(drop=True)
        logging.info("Historical stock price context loaded.")
        return df_subset
    except Exception as e:
        print(Fore.RED + Style.BRIGHT + f"ERROR: Failed to load historical context: {e}")
        logging.error(f"Failed to load historical context: {e}")
        sys.exit(1)

def get_latest_indicators(df_subset):
    """Calculates technical indicators for the latest available record."""
    # Ensure indicators exist on subset
    df = df_subset.copy()
    df['Prev_Close'] = df['Close'].shift(1)
    df['MA50'] = df['Close'].rolling(window=50).mean()
    df['MA100'] = df['Close'].rolling(window=100).mean()
    df['MA200'] = df['Close'].rolling(window=200).mean()
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volatility'] = df['Daily_Return'].rolling(window=21).std()
    
    latest_row = df.iloc[-1]
    return latest_row

def detect_market_trend(ma50, ma100, ma200):
    if ma50 > ma100 > ma200:
        return "BULLISH", Fore.GREEN
    elif ma50 < ma100 < ma200:
        return "BEARISH", Fore.RED
    else:
        return "SIDEWAYS / CONSOLIDATING", Fore.YELLOW

def validate_positive_float(prompt):
    """Validates user input is a positive float."""
    while True:
        try:
            val = float(input(prompt).strip())
            if val <= 0:
                print(Fore.RED + "Value must be strictly greater than 0. Please try again.")
                continue
            return val
        except ValueError:
            print(Fore.RED + "Invalid input format. Please enter a valid decimal number.")

def get_user_inputs():
    """Prompts and validates all inputs for today's market session."""
    print_header("Enter Today's Market Data")
    print(Fore.CYAN + "Please enter the daily stock metrics below:")
    
    open_p = validate_positive_float("  Enter OPEN Price (₹): ")
    
    # Loop for High with validation against Open
    while True:
        high_p = validate_positive_float("  Enter HIGH Price (₹): ")
        if high_p < open_p:
            print(Fore.RED + f"Validation Error: HIGH price (₹{high_p}) cannot be lower than OPEN price (₹{open_p}).")
            continue
        break
        
    # Loop for Low with validation against Open and High
    while True:
        low_p = validate_positive_float("  Enter LOW Price (₹): ")
        if low_p > open_p:
            print(Fore.RED + f"Validation Error: LOW price (₹{low_p}) cannot be higher than OPEN price (₹{open_p}).")
            continue
        if low_p > high_p:
            print(Fore.RED + f"Validation Error: LOW price (₹{low_p}) cannot be higher than HIGH price (₹{high_p}).")
            continue
        break
        
    # Loop for Close with validation against High and Low
    while True:
        close_p = validate_positive_float("  Enter CLOSE Price (₹): ")
        if close_p > high_p:
            print(Fore.RED + f"Validation Error: CLOSE price (₹{close_p}) cannot exceed HIGH price (₹{high_p}).")
            continue
        if close_p < low_p:
            print(Fore.RED + f"Validation Error: CLOSE price (₹{close_p}) cannot be lower than LOW price (₹{low_p}).")
            continue
        break
        
    volume = validate_positive_float("  Enter VOLUMES Traded: ")
    
    print(Fore.GREEN + "\n✓ Inputs validated successfully!\n")
    return open_p, high_p, low_p, close_p, volume

def process_today_features(df_subset, open_p, high_p, low_p, close_p, volume, features):
    """Integrates today's session inputs into history and calculates features for prediction."""
    # Append user inputs as a new row to historical context
    temp_df = df_subset[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']].copy()
    
    tomorrow_dummy_date = temp_df['Date'].iloc[-1] + datetime.timedelta(days=1)
    
    new_row = {
        'Date': tomorrow_dummy_date,
        'Open': open_p,
        'High': high_p,
        'Low': low_p,
        'Close': close_p,
        'Volume': volume
    }
    
    temp_df = pd.concat([temp_df, pd.DataFrame([new_row])], ignore_index=True)
    
    # Calculate indicators
    temp_df['Prev_Close'] = temp_df['Close'].shift(1)
    temp_df['MA50'] = temp_df['Close'].rolling(window=50).mean()
    temp_df['MA100'] = temp_df['Close'].rolling(window=100).mean()
    temp_df['MA200'] = temp_df['Close'].rolling(window=200).mean()
    temp_df['Daily_Return'] = temp_df['Close'].pct_change()
    temp_df['Volatility'] = temp_df['Daily_Return'].rolling(window=21).std()
    temp_df['Price_Range'] = temp_df['High'] - temp_df['Low']
    temp_df['Open_Close_Diff'] = temp_df['Open'] - temp_df['Close']
    
    # Extract the last row (which represents 'today')
    today_row = temp_df.iloc[-1]
    
    # Wrap in DataFrame with column names to prevent scikit-learn warnings
    today_features_df = pd.DataFrame([today_row[features]], columns=features)
    
    # Volatility of the daily returns (for confidence interval)
    volatility = today_row['Volatility']
    
    return today_features_df, volatility

def log_prediction_to_history(open_p, high_p, low_p, close_p, volume, pred_p, trend, conf_range):
    """Appends prediction details to predictions/prediction_history.csv."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    new_entry = {
        "Timestamp": timestamp,
        "Open": open_p,
        "High": high_p,
        "Low": low_p,
        "Close": close_p,
        "Volume": volume,
        "Predicted Price": round(pred_p, 2),
        "Trend": trend,
        "Confidence Range": conf_range
    }
    
    df_new = pd.DataFrame([new_entry])
    
    if not os.path.exists(HISTORY_PATH):
        df_new.to_csv(HISTORY_PATH, index=False)
    else:
        df_new.to_csv(HISTORY_PATH, mode='a', header=False, index=False)
        
    logging.info(f"Logged prediction to history: Pred Price {pred_p:.2f}, Trend {trend}.")

def main():
    print_header("Infosys Stock Prediction Console")
    
    # 1. Load ML assets
    regressor, classifier, scaler = load_ml_assets()
    
    # 2. Load latest historical context
    df_context = load_historical_context()
    latest_hist = get_latest_indicators(df_context)
    
    # 3. Display current market context
    print(Fore.CYAN + "Latest Historical Market Context (Yahoo Finance):")
    context_data = [
        ["Last Recorded Date", latest_hist['Date'].strftime('%Y-%m-%d')],
        ["Previous Close Price", f"₹ {latest_hist['Close']:.2f}"],
        ["50-day Moving Average (MA50)", f"₹ {latest_hist['MA50']:.2f}"],
        ["100-day Moving Average (MA100)", f"₹ {latest_hist['MA100']:.2f}"],
        ["200-day Moving Average (MA200)", f"₹ {latest_hist['MA200']:.2f}"],
        ["21-day Rolling Volatility", f"{latest_hist['Volatility'] * 100:.2f}%"],
        ["Daily return", f"{latest_hist['Daily_Return'] * 100:.2f}%"]
    ]
    print(tabulate(context_data, headers=[Fore.CYAN + "Indicator", Fore.CYAN + "Value"], tablefmt="grid"))
    
    trend, color_code = detect_market_trend(latest_hist['MA50'], latest_hist['MA100'], latest_hist['MA200'])
    print(Fore.YELLOW + "\nOverall Market Trend: " + color_code + Style.BRIGHT + trend + "\n")
    
    # 4. Get today's market details from user
    open_p, high_p, low_p, close_p, volume = get_user_inputs()
    
    # 5. Process features
    features = [
        'Open', 'High', 'Low', 'Close', 'Volume', 
        'Prev_Close', 'MA50', 'MA100', 'MA200', 
        'Daily_Return', 'Volatility', 'Price_Range', 'Open_Close_Diff'
    ]
    today_df, volatility = process_today_features(df_context, open_p, high_p, low_p, close_p, volume, features)
    
    # 6. Scale features keeping column names
    today_scaled = pd.DataFrame(scaler.transform(today_df), columns=features)
    
    # 7. Regress Tomorrow's Close Price
    predicted_close = regressor.predict(today_scaled)[0]
    
    # 8. Classify Tomorrow's Direction (UP/DOWN)
    prob_up = classifier.predict_proba(today_scaled)[0][1] * 100
    prob_down = 100.0 - prob_up
    
    # 9. Confidence range calculations
    # Confidence range = Pred_Close +/- 1.96 * Volatility * Close_input
    # Volatility is standard deviation of daily percentage return.
    # Therefore, price standard deviation is volatility * Close.
    price_std = volatility * close_p
    margin_of_error = 1.96 * price_std
    conf_lower = max(0.0, predicted_close - margin_of_error)
    conf_upper = predicted_close + margin_of_error
    
    conf_range_str = f"₹ {conf_lower:.2f} to ₹ {conf_upper:.2f}"
    
    # Determine predicted trend (based on Close_input vs predicted_close)
    predicted_trend = "BULLISH" if predicted_close > close_p else "BEARISH"
    trend_color = Fore.GREEN if predicted_trend == "BULLISH" else Fore.RED
    
    # 10. Display Outputs
    border = "=" * 45
    print(Fore.CYAN + Style.BRIGHT + border)
    print(Fore.YELLOW + Style.BRIGHT + "TOMORROW'S PREDICTED CLOSING PRICE".center(45, " "))
    print(Fore.GREEN + Style.BRIGHT + f"₹ {predicted_close:.2f}".center(45, " "))
    print(Fore.CYAN + Style.BRIGHT + border)
    
    print("\n" + Fore.CYAN + Style.BRIGHT + "Forecasting Details:")
    details = [
        ["Predicted Price Trend", trend_color + Style.BRIGHT + predicted_trend],
        ["UP Probability", f"{prob_up:.1f}%"],
        ["DOWN Probability", f"{prob_down:.1f}%"],
        ["95% Confidence Range", conf_range_str]
    ]
    print(tabulate(details, tablefmt="simple"))
    print()
    
    # Confidence explanation
    print(Fore.YELLOW + Style.BRIGHT + "Confidence Analysis Explanation:")
    print(f"  - The 95% confidence interval is based on the recent 21-day rolling volatility ({volatility * 100:.2f}%).")
    if volatility > 0.02:
        print(Fore.RED + "  - NOTICE: High volatility detected. Price fluctuations are wider, lowering prediction precision.")
    else:
        print(Fore.GREEN + "  - NOTICE: Volatility is low/stable, indicating more stable and consolidated price movement.")
    print("  - Remember: Stock markets are volatile. Predictions are estimations and do not account for external black swan news events.\n")
    
    # 11. Store prediction to history CSV
    log_prediction_to_history(open_p, high_p, low_p, close_p, volume, predicted_close, predicted_trend, conf_range_str)
    print(Fore.GREEN + Style.BRIGHT + f"✓ Prediction successfully stored in: {os.path.relpath(HISTORY_PATH, BASE_DIR)}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(Fore.RED + "\nSession cancelled by user.")
        sys.exit(0)
    except Exception as e:
        import traceback
        print(Fore.RED + f"FATAL ERROR: Prediction execution failed: {e}")
        logging.error(f"Prediction failed: {e}\n{traceback.format_exc()}")
        sys.exit(1)
