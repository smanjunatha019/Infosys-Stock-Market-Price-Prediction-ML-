# Infosys Stock Market Price Prediction using Machine Learning

A complete, professional, and modular Python-based machine learning forecasting system that predicts the next trading day's closing price for Infosys Limited (`INFY.NS`) using 20 years of daily historical data. 

This project is terminal-based (no GUI, website, or Streamlit) and uses advanced, clean, and robust coding principles, making it highly suitable for university mini-project evaluations, academic presentations, and viva examinations.

---

## Project Objectives

*   **Forecasting Target**: Predict tomorrow's closing stock price of Infosys (`INFY.NS`).
*   **Classification Target**: Predict the probability of tomorrow's stock price going `UP` or `DOWN`.
*   **Data Collection**: Automatically retrieve 20 years of daily historical stock data from Yahoo Finance.
*   **Feature Engineering**: Calculate technical indicators (Moving Averages, Daily Return, Volatility, Price Range, Open-Close Spread).
*   **Machine Learning**: Train, optimize (GridSearchCV), and compare multiple regression models (Linear Regression, Decision Tree, Random Forest, XGBoost) and a classifier model (Random Forest Classifier).
*   **Risk Analysis**: Calculate financial parameters (Average Return, Annualized Volatility, and Maximum Drawdown).
*   **dynamic forecasting**: Perform a 7-day recursive future forecast with dynamic indicator updates.
*   **CLI Interface**: Provide an interactive prediction console with strict validations and logging.

---

## Directory Structure

```
stock_market_prediction/
│
├── data/
│   └── INFY.csv                    # Downloaded historical raw stock data
│
├── models/
│   ├── best_model.pkl              # Serialized best regression model
│   ├── best_classifier.pkl         # Serialized direction classifier
│   ├── scaler.pkl                  # Fitted StandardScaler object
│   ├── model_results.txt           # Model cross-validation and metrics summary
│   └── model_interpretation.txt    # Feature importance and qualitative analysis
│
├── visuals/
│   ├── closing_price.png           # 20-year historical closing price trend
│   ├── volume.png                  # Historical volume graph
│   ├── moving_average.png          # Comparison of Close with MA50, MA100, MA200
│   ├── heatmap.png                 # Technical indicator correlation heatmap
│   ├── prediction_graph.png        # Actual vs Predicted closing price (Test set)
│   ├── future_prediction.png       # 7-day recursive future forecast
│   ├── feature_importance.png      # Feature importance rankings
│   ├── model_comparison.png        # Comparison bar chart for RMSE, MAE, R²
│   └── candlestick_chart.png       # Candlestick chart for the last 6 months
│
├── predictions/
│   └── prediction_history.csv      # Persistent history of user predictions
│
├── logs/
│   └── project.log                 # System-wide activity and exception log
│
├── download_data.py                # Script to download and clean data
├── train_model.py                  # Script to engineer features, tune, and train models
├── predict.py                      # Interactive terminal prediction console
├── requirements.txt                # Project dependencies
├── project_summary.txt             # Summary file for presentation reference
└── README.md                       # Comprehensive documentation
```

---

## Technical Indicators Explained

1.  **Prev_Close** (`Close.shift(1)`): Today's closing price. In time-series prediction, yesterday's value strongly anchors tomorrow's.
2.  **MA50, MA100, MA200**: Simple Moving Averages. They smooth short, medium, and long-term price trends. 
    *   *Bullish Signal*: $\text{MA50} > \text{MA100} > \text{MA200}$
    *   *Bearish Signal*: $\text{MA50} < \text{MA100} < \text{MA200}$
3.  **Daily_Return**: Percentage return of today compared to yesterday. Captures market momentum.
4.  **Volatility**: 21-day rolling standard deviation of daily returns. Reflects recent price swings and uncertainty.
5.  **Price_Range** ($\text{High} - \text{Low}$): Daily trading spread; indicates intraday price dispersion.
6.  **Open_Close_Diff** ($\text{Open} - \text{Close}$): Spread between open and close. Indicates intraday pressure.

---

## Machine Learning Pipeline

```
[Yahoo Finance API] ──> [download_data.py] ──> [data/INFY.csv]
                                                     │
                                                     ▼
                                            [train_model.py]
                                                     │
   ┌─────────────────────────────────────────────────┴────────────────────────────────────────────────┐
   ▼                                                 ▼                                                ▼
[Feature Engineering]                       [Train/Test Split]                               [Feature Scaling]
- Technical Indicators                      - Time-Series Safe Split                         - StandardScaler
- Trend Detection                           - 80% Training, 20% Testing                      - DataFrame Wrapper
   │                                                 │                                                │
   ▼                                                 ▼                                                ▼
[Hyperparameter Tuning]                     [Model Evaluation]                               [Dynamic Forecast]
- GridSearchCV                              - Regression (RMSE, MAE, R²)                     - 7-Day Recursive
- TimeSeriesSplit CV                        - Classify UP/DOWN Prob.                          - Update indicators
   │                                                 │                                                │
   └─────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                     ▼
                                           [Serialized Models]
                                     (best_model, classifier, scaler)
                                                     │
                                                     ▼
                                              [predict.py] <─── [User Inputs]
                                                     │
                                                     ▼
                                          [Tomorrow's Price (₹)]
                                          [Confidence Range (₹)]
                                          [UP/DOWN Probabilities]
                                          [History Logging]
```

---

## Installation & Execution Guide

### Prerequisites
Make sure Python 3.12+ is installed on your computer.

### Step 1: Install Dependencies
Open your command terminal and navigate to the project directory, then run:
```bash
pip install -r requirements.txt
```

### Step 2: Download Stock Market Data
Run the data extraction utility. If a dataset already exists, it will prompt you whether to update it:
```bash
python download_data.py
```

### Step 3: Run Model Training & Evaluation
Generate indicators, execute GridSearch tuning, run cross-validation, evaluate risk, output visual graphs, and serialize models:
```bash
python train_model.py
```

### Step 4: Run Stock Price Prediction Console
Execute the interactive CLI. The system loads context, queries user inputs, and displays tomorrow's prediction:
```bash
python predict.py
```

---

## Sample Terminal Outputs

### download_data.py
```
============================================================
               INFOSYS STOCK DATA DOWNLOADER
============================================================

Attempt 1/3: Fetching 20 years of daily data for INFY.NS from Yahoo Finance...
SUCCESS: Downloaded 4930 rows of data.
SUCCESS: Dataset saved successfully to: data/INFY.csv

============================================================
                      DATASET SUMMARY
============================================================
+-------------------+--------------------+
| Metadata          | Value              |
+-------------------+--------------------+
| File Path         | data/INFY.csv      |
| File Size         | 345.12 KB          |
| Total Rows (Days) | 4930               |
| Total Columns     | 6                  |
| Start Date        | 2006-06-06         |
| End Date          | 2026-06-06         |
+-------------------+--------------------+
```

### train_model.py
```
============================================================
        INFOSYS STOCK MARKET PRICE PREDICTION SYSTEM
============================================================

Generating historical stock market visualizations...
SUCCESS: Visualizations exported to: visuals/

============================================================
                    HYPERPARAMETER TUNING
============================================================
Tuning Random Forest Regressor via GridSearchCV...
Best RF Parameters: {'max_depth': 10, 'n_estimators': 100}
Best RF CV MSE Score: 124.5241

============================================================
                 REGRESSION MODEL EVALUATION
============================================================
+-----------------------+------------+-----------+------------+--------------------+
| Model Name            | RMSE (₹) ↓ | MAE (₹) ↓ | R² Score ↑ | Direction Accuracy |
+-----------------------+------------+-----------+------------+--------------------+
| Naive Baseline        | 24.1205    | 16.4250   | -0.0123    | 0.00%              |
| Linear Regression     | 18.2415    | 12.1120   | 0.9854     | 54.32%             |
| Decision Tree         | 21.0542    | 14.8540   | 0.9712     | 51.10%             |
| Random Forest (Tuned) | 17.5124    | 11.8950   | 0.9882     | 55.45%             |
+-----------------------+------------+-----------+------------+--------------------+

SUCCESS: Best model is 'Random Forest (Tuned)' with R²: 0.9882
Best model saved to: models/best_model.pkl

============================================================
             CLASSIFICATION MODEL (UP/DOWN)
============================================================
Tuning Random Forest Classifier to predict Direction...
Best RF Classifier Parameters: {'max_depth': 5, 'n_estimators': 100}
+-----------------------+---------+
| Classification Metric | Score   |
+-----------------------+---------+
| Accuracy              | 56.40%  |
| Precision             | 55.90%  |
| Recall                | 57.20%  |
| ROC AUC Score         | 58.10%  |
+-----------------------+---------+
```

### predict.py
```
============================================================
              INFOSYS STOCK PREDICTION CONSOLE
============================================================

Latest Historical Market Context (Yahoo Finance):
+--------------------------------+-----------------+
| Indicator                      | Value           |
+--------------------------------+-----------------+
| Last Recorded Date             | 2026-06-05      |
| Previous Close Price           | ₹ 1582.40       |
| 50-day Moving Average (MA50)   | ₹ 1541.25       |
| 100-day Moving Average (MA100) | ₹ 1512.80       |
| 200-day Moving Average (MA200) | ₹ 1475.40       |
| 21-day Rolling Volatility      | 1.34%           |
+--------------------------------+-----------------+

Overall Market Trend: BULLISH

============================================================
                  ENTER TODAY'S MARKET DATA
============================================================
  Enter OPEN Price (₹): 1585.00
  Enter HIGH Price (₹): 1605.00
  Enter LOW Price (₹): 1580.00
  Enter CLOSE Price (₹): 1598.50
  Enter VOLUMES Traded: 4500000

✓ Inputs validated successfully!

=============================================
     TOMORROW'S PREDICTED CLOSING PRICE
                  ₹ 1604.85
=============================================

Forecasting Details:
- Predicted Price Trend: BULLISH
- UP Probability: 68.2%
- DOWN Probability: 31.8%
- 95% Confidence Range: ₹ 1562.96 to ₹ 1646.74

Confidence Analysis Explanation:
  - The 95% confidence interval is based on the recent 21-day rolling volatility (1.34%).
  - NOTICE: Volatility is low/stable, indicating more stable price movement.

✓ Prediction successfully stored in: predictions/prediction_history.csv
```

---

## Limitations

1.  **Macroeconomic Shocks**: Unexpected policy updates, political variables, and international stock indices impacts are not captured.
2.  **Corporate Events**: Financial statements, leadership revisions, and dividend distribution adjustments are ignored by price history models.
3.  **Error Propagation**: In recursive multi-step forecasting, errors accumulate with each predicted step.

---

## University Viva Q&A

**Q1: Why did you perform a sequential train-test split instead of using standard `train_test_split`?**
*   *Answer*: Stock market data is time-series data. If we use random shuffling, tomorrow's price can end up in the training set to predict today's price. This introduces look-ahead bias and data leakage, making model metrics artificially high while rendering it useless for real-world trading.

**Q2: What is the Naive Baseline, and why is it important in stock forecasting?**
*   *Answer*: The Naive Baseline assumes tomorrow's price is exactly equal to today's closing price. In financial forecasting, prices are heavily autocorrelated. Beating this simple rule is highly difficult, and measuring our ML models against this baseline validates whether the machine learning pipeline is learning actual patterns or just repeating the last known price.

**Q3: How is the confidence interval calculated, and what does it mean?**
*   *Answer*: We compute the standard deviation of daily returns over a 21-day sliding window to estimate volatility. The confidence interval represents $\text{Predicted Price} \pm (1.96 \times \text{Volatility} \times \text{Close})$. This statistically shows the range within which tomorrow's price is expected to fall 95% of the time, reflecting recent market risk.

**Q4: How did you handle the scikit-learn warning about feature names?**
*   *Answer*: Scikit-learn issues warnings if models are trained on pandas DataFrames (which contain column labels) but evaluated on raw NumPy arrays. We ensured that during feature scaling, cross-validation, and prediction, the scaled datasets are always wrapped back into pandas DataFrames preserving original feature names.

**Q5: Why did you include both Regression and Classification models?**
*   *Answer*: Regression models predict the exact closing price, but they are prone to lag. Classification models predict the binary direction (UP/DOWN) and output class probabilities. Combining both gives a trader the expected price point and the directional confidence, facilitating better risk management.

---

## PPT Presentation Structure

*   **Slide 1: Project Title & Introduction**
    *   *Content*: Project Name, Student Details, Advisor Details, and Objective (Predict tomorrow's INFY closing price).
*   **Slide 2: System Architecture**
    *   *Content*: Flowchart from data download, engineering, model training, cross-validation, to final CLI predictions.
*   **Slide 3: Technical Indicators & Feature Engineering**
    *   *Content*: Details about engineered features (MA50, MA100, MA200, Volatility, Price Range) and how they capture market dynamics.
*   **Slide 4: Machine Learning Modeling & Tuning**
    *   *Content*: Explanation of Regression models vs. Classifier model, GridSearchCV hyperparameter tuning, and TimeSeriesSplit.
*   **Slide 5: Performance Results & Baseline Comparison**
    *   *Content*: Results comparison table (RMSE, MAE, R², Direction Accuracy) comparing ML models with the Naive Baseline.
*   **Slide 6: Visualizations & Analysis**
    *   *Content*: Discussion of the generated visuals (candlestick charts, correlation heatmap, feature importance rankings).
*   **Slide 7: Risk Analysis & Dynamic Forecasting**
    *   *Content*: Explanation of Annualized Volatility, Max Drawdown, and the 7-Day recursive forecasting engine.
*   **Slide 8: Conclusion & Future Scope**
    *   *Content*: Summary of findings, model limitations, and prospective improvements (Sentiment analysis, LSTM).
