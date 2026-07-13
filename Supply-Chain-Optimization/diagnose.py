import pandas as pd
import numpy as np
from pathlib import Path
import os

def diagnose():
    # Paths
    artifacts_dir = Path("artifacts")
    train_path = artifacts_dir / "train.csv"
    test_path = artifacts_dir / "test.csv"
    
    # 1. Data Aggregation Check
    print("=== 1. Data Aggregation Check ===")
    df_train = pd.read_csv(train_path, encoding='latin-1', usecols=['order_date_dateorders', 'order_item_quantity'])
    df_test = pd.read_csv(test_path, encoding='latin-1', usecols=['order_date_dateorders', 'order_item_quantity'])
    
    df_train['order_date_dateorders'] = pd.to_datetime(df_train['order_date_dateorders'], errors='coerce')
    df_test['order_date_dateorders'] = pd.to_datetime(df_test['order_date_dateorders'], errors='coerce')
    
    df_train = df_train.dropna(subset=['order_date_dateorders'])
    df_test = df_test.dropna(subset=['order_date_dateorders'])
    
    agg_train = df_train.set_index('order_date_dateorders')['order_item_quantity'].resample('D').sum()
    agg_test = df_test.set_index('order_date_dateorders')['order_item_quantity'].resample('D').sum()
    
    print("First 20 aggregated train daily values:")
    print(agg_train.head(20).to_string())
    print("\nTrain Sparsity: {:.2f}% of days have 0 demand".format(100 * (agg_train == 0).mean()))
    print("Test Sparsity: {:.2f}% of days have 0 demand".format(100 * (agg_test == 0).mean()))
    
    # 2. Train/Test Split Check
    print("\n=== 2. Train/Test Split Check ===")
    train_dates = agg_train.index
    test_dates = agg_test.index
    
    print(f"Train date range: {train_dates.min()} to {train_dates.max()}")
    print(f"Test date range : {test_dates.min()} to {test_dates.max()}")
    
    overlap = len(train_dates.intersection(test_dates))
    print(f"Overlap between train and test dates: {overlap} days")
    if overlap > 0:
        print("-> The split is RANDOM (data leakage present because dates overlap).")
    else:
        print("-> The split is CHRONOLOGICAL.")
        
    # 3. Scaling Check
    print("\n=== 3. Scaling Check ===")
    print("From reading demand_forecasting.py: _fit_scaler is called on train, and _transform_scaler on test.")
    print("BUT since train/test split might be random and interleaved by day, the scaler is essentially fitting on the full time range.")
    
    # 4. Sequence Construction Check
    print("\n=== 4. Sequence Construction Check ===")
    print("In demand_forecasting.py, TimeSeriesDataset slides a window of seq_len=14 over the arrays.")
    print("Since train and test are aggregated separately, does the sequence cross over? No, the separate datasets prevent cross-over.")
    print("However, if the split was random before aggregation, train and test both have missing days which are filled with 0.0 by resample('D').sum()! This creates massive artificial zeroes.")
    
    # 5. Target Distribution Check
    print("\n=== 5. Target Distribution Check ===")
    print(f"Train demand - Mean: {agg_train.mean():.2f}, Std: {agg_train.std():.2f}, Min: {agg_train.min()}, Max: {agg_train.max()}")
    print(f"Test demand  - Mean: {agg_test.mean():.2f}, Std: {agg_test.std():.2f}, Min: {agg_test.min()}, Max: {agg_test.max()}")

if __name__ == "__main__":
    diagnose()
