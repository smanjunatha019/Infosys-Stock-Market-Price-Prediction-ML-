#!/usr/bin/env python
"""
Infosys Stock Market Price Prediction using Machine Learning
Data Collection Script - download_data.py

This script downloads 20 years of daily historical stock price data for Infosys 
(Ticker: INFY.NS) from Yahoo Finance, performs initial cleaning (removing duplicates, 
checking for missing values), and saves the dataset to the 'data/' directory.
"""

import os
import sys
import time
import datetime
import logging
import pandas as pd
import yfinance as yf
from colorama import init, Fore, Back, Style
from tabulate import tabulate

# Initialize Colorama for colored terminal output
init(autoreset=True)

# Define paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LOG_DIR = os.path.join(BASE_DIR, "logs")
CSV_PATH = os.path.join(DATA_DIR, "INFY.csv")
LOG_PATH = os.path.join(LOG_DIR, "project.log")

# Create directories if they do not exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Configure Logging
logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

def print_header(title):
    """Prints a styled header in the terminal."""
    border = "=" * 60
    print(Fore.CYAN + Style.BRIGHT + border)
    print(Fore.YELLOW + Style.BRIGHT + f" {title.upper()} ".center(60, " "))
    print(Fore.CYAN + Style.BRIGHT + border + "\n")

def check_existing_data():
    """Checks if dataset already exists and queries user for update."""
    if os.path.exists(CSV_PATH):
        print(Fore.CYAN + f"INFO: Dataset file found at: {os.path.relpath(CSV_PATH, BASE_DIR)}")
        try:
            # Check if running in a non-interactive environment
            if not sys.stdin.isatty():
                print(Fore.GREEN + "Non-interactive shell detected. Defaulting to keep existing dataset.")
                logging.info("Existing dataset found. Skipping download in non-interactive mode.")
                return True
                
            response = input(Fore.YELLOW + "Dataset already exists. Do you want to refresh data? (Y/N): ").strip().upper()
            if response == 'Y':
                print(Fore.YELLOW + "Proceeding to redownload stock data...")
                logging.info("User requested data refresh. Initiating download.")
                return False
            else:
                print(Fore.GREEN + "Using existing dataset. Skipping download.\n")
                logging.info("User declined data refresh. Using existing dataset.")
                return True
        except (EOFError, KeyboardInterrupt):
            print(Fore.GREEN + "\nDefaulting to keep existing dataset.")
            logging.info("Input interrupted. Using existing dataset.")
            return True
    return False

def show_dataset_summary(df, path):
    """Displays a detailed, formatted summary of the downloaded dataset in the terminal."""
    print_header("Dataset Summary")
    
    # Basic Metadata
    file_size = os.path.getsize(path) / 1024  # Size in KB
    rows, cols = df.shape
    
    # Ensure Index is datetime and sorted for date range calculation
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'Date' in df.columns:
            date_col = pd.to_datetime(df['Date'])
            start_date = date_col.min().strftime('%Y-%m-%d')
            end_date = date_col.max().strftime('%Y-%m-%d')
        else:
            start_date = "N/A"
            end_date = "N/A"
    else:
        start_date = df.index.min().strftime('%Y-%m-%d')
        end_date = df.index.max().strftime('%Y-%m-%d')
        
    metadata = [
        ["File Path", os.path.relpath(path, BASE_DIR)],
        ["File Size", f"{file_size:.2f} KB"],
        ["Total Rows (Days)", rows],
        ["Total Columns", cols],
        ["Start Date", start_date],
        ["End Date", end_date],
        ["Download Time", datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    ]
    print(tabulate(metadata, headers=[Fore.CYAN + "Metadata", Fore.CYAN + "Value"], tablefmt="grid"))
    print()

    # Column info & missing values
    print(Fore.GREEN + Style.BRIGHT + "Columns & Missing Values Status:")
    col_info = []
    for col in df.columns:
        null_count = df[col].isnull().sum()
        col_info.append([col, df[col].dtype, null_count, "OK" if null_count == 0 else "MISSING VALUES"])
    print(tabulate(col_info, headers=[Fore.CYAN + "Column Name", Fore.CYAN + "Data Type", Fore.CYAN + "Null Count", Fore.CYAN + "Status"], tablefmt="simple"))
    print()

    # First 5 rows
    print(Fore.GREEN + Style.BRIGHT + "First 5 Rows of the Dataset:")
    # Reset index for displaying date in tabulate if index is Date
    if df.index.name == 'Date' or isinstance(df.index, pd.DatetimeIndex):
        display_df = df.reset_index()
    else:
        display_df = df.copy()
    
    # Format float values for clean terminal display
    for col in display_df.select_dtypes(include=['float64', 'float32']).columns:
        display_df[col] = display_df[col].map(lambda x: f"{x:.2f}")
        
    print(tabulate(display_df.head(), headers="keys", tablefmt="pretty", showindex=False))
    print("\n" + Fore.GREEN + Style.BRIGHT + "SUCCESS: Data verified successfully!" + Style.RESET_ALL + "\n")

def download_infosys_data():
    """Downloads historical stock price data for Infosys."""
    print_header("Infosys Stock Data Downloader")
    
    if check_existing_data():
        try:
            df = pd.read_csv(CSV_PATH)
            # Handle index if 'Date' exists
            if 'Date' in df.columns:
                df.set_index('Date', inplace=True)
            show_dataset_summary(df, CSV_PATH)
            return
        except Exception as e:
            print(Fore.RED + f"ERROR: Failed to read existing dataset: {e}. Re-downloading...")
            logging.error(f"Failed to read existing dataset: {e}. Forcing re-download.")

    ticker = "INFY.NS"
    retries = 3
    delay = 2
    df = None
    
    for attempt in range(1, retries + 1):
        try:
            print(Fore.CYAN + f"Attempt {attempt}/{retries}: Fetching 20 years of daily data for {ticker} from Yahoo Finance...")
            # Download data using yfinance
            df = yf.download(ticker, period="20y", interval="1d")
            
            if df is not None and not df.empty:
                print(Fore.GREEN + f"SUCCESS: Downloaded {len(df)} rows of data.")
                logging.info(f"Successfully downloaded {len(df)} rows of data for {ticker}.")
                break
        except Exception as e:
            print(Fore.RED + f"Attempt {attempt} failed with error: {e}")
            logging.warning(f"Download attempt {attempt} failed: {e}")
            if attempt < retries:
                time.sleep(delay)
                delay *= 2  # Exponential backoff
            else:
                print(Fore.RED + Style.BRIGHT + "FATAL: All download attempts failed. Please check your network connection.")
                logging.error("All download attempts failed.")
                sys.exit(1)

    if df is None or df.empty:
        print(Fore.RED + Style.BRIGHT + "ERROR: Downloaded dataset is empty. Check ticker symbol or internet connection.")
        logging.error("Downloaded dataset is empty.")
        sys.exit(1)

    # Multi-index columns clean-up if yfinance returns multi-index (common in newer versions of yfinance)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Ensure index is named Date
    df.index.name = 'Date'
    
    # 1. Duplicate Row Removal
    initial_len = len(df)
    df = df[~df.index.duplicated(keep='first')]
    final_len = len(df)
    if initial_len != final_len:
        duplicates_removed = initial_len - final_len
        print(Fore.YELLOW + f"WARNING: Removed {duplicates_removed} duplicate date entries from the dataset.")
        logging.info(f"Removed {duplicates_removed} duplicate dates.")
        
    # 2. Missing Value Check & Handling
    missing_report = df.isnull().sum()
    has_missing = missing_report.sum() > 0
    if has_missing:
        print(Fore.YELLOW + "WARNING: Missing values detected in the downloaded dataset:")
        for col, count in missing_report.items():
            if count > 0:
                print(Fore.YELLOW + f"  - Column '{col}': {count} missing values")
        
        # Forward fill and backward fill missing values to maintain time-series integrity
        print(Fore.CYAN + "Imputing missing values using Forward-Fill and Backward-Fill...")
        df = df.ffill().bfill()
        logging.info("Missing values imputed using ffill and bfill.")
    else:
        logging.info("No missing values detected in the downloaded dataset.")

    # Save to CSV
    try:
        # Reset index to save 'Date' as a column in the CSV file
        df_to_save = df.reset_index()
        df_to_save.to_csv(CSV_PATH, index=False)
        print(Fore.GREEN + Style.BRIGHT + f"SUCCESS: Dataset saved successfully to: {os.path.relpath(CSV_PATH, BASE_DIR)}\n")
        logging.info(f"Dataset saved to: {CSV_PATH}")
        
        # Show summary in terminal
        show_dataset_summary(df, CSV_PATH)
        
    except Exception as e:
        print(Fore.RED + Style.BRIGHT + f"ERROR: Failed to save dataset to disk: {e}")
        logging.error(f"Failed to save dataset: {e}")
        sys.exit(1)

if __name__ == "__main__":
    try:
        download_infosys_data()
    except KeyboardInterrupt:
        print(Fore.RED + "\nOperation interrupted by user.")
        logging.info("Data download script interrupted by user.")
        sys.exit(0)
