import os
import sys
import argparse
import yaml
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple

# Add project root to sys.path to enable importing the 'src' module when run directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.preprocessing.indicators import compute_indicators
from src.utils.logger import setup_logger

def parse_args():
    parser = argparse.ArgumentParser(description="Process features and normalize data.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file.")
    return parser.parse_args()

def load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def build_features(config: Dict[str, Any], logger) -> Tuple[pd.DataFrame, List[str]]:
    """Load raw data, compute indicators for each stock, and align them by date.

    Args:
        config: Configuration dict.
        logger: Logger instance.

    Returns:
        Tuple[pd.DataFrame, List[str]]: Aligned features DataFrame and final list of valid tickers.
    """
    data_config = config['data']
    raw_dir = data_config['raw_dir']
    tickers: List[str] = data_config['tickers']
    
    raw_dfs = {}
    for ticker in tickers:
        file_path = os.path.join(raw_dir, f"{ticker}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, parse_dates=['Date'])
            if len(df) > 0:
                raw_dfs[ticker] = df
            else:
                logger.warning(f"Empty data file for {ticker}")
        else:
            logger.warning(f"Raw data file not found for {ticker}")
            
    if not raw_dfs:
        raise ValueError("No stock data files loaded successfully.")

    # 1. Determine common dates
    # Find the count of dates per stock to determine listing age
    date_counts = {ticker: len(df) for ticker, df in raw_dfs.items()}
    max_dates = max(date_counts.values())
    
    # Filter out stocks with too few dates (e.g. listed after 2015)
    # Using 95% threshold to ensure we get a balanced panel of stocks with long histories
    min_date_threshold = int(0.95 * max_dates)
    valid_tickers = [ticker for ticker, count in date_counts.items() if count >= min_date_threshold]
    logger.info(f"Filtered tickers from {len(tickers)} to {len(valid_tickers)} based on historical completeness.")
    
    # Compute indicators for valid stocks
    processed_dfs = {}
    for ticker in valid_tickers:
        logger.info(f"Computing features for {ticker}...")
        df_feats = compute_indicators(raw_dfs[ticker], config)
        
        # Add target column: next-day return (Close[t+1] - Close[t]) / Close[t]
        # Equivalent to shift(-1) of daily return
        df_feats['Target_Return'] = df_feats['Daily_Return'].shift(-1)
        # Target direction: 1 if Target_Return > 0 else 0
        df_feats['Target_Direction'] = (df_feats['Target_Return'] > 0).astype(int)
        
        # Drop rows where indicators are NaN (due to rolling windows)
        df_feats = df_feats.dropna(subset=['Volatility_60', 'RSI', 'MACD'])
        processed_dfs[ticker] = df_feats
        
    # Find intersection of dates across all valid stocks
    common_dates = None
    for ticker, df in processed_dfs.items():
        ticker_dates = set(df['Date'])
        if common_dates is None:
            common_dates = ticker_dates
        else:
            common_dates = common_dates.intersection(ticker_dates)
            
    common_dates_sorted = sorted(list(common_dates))
    logger.info(f"Aligned dataset on {len(common_dates_sorted)} common trading dates.")
    
    # Re-index each stock dataframe to the common dates
    final_dfs = []
    for ticker in valid_tickers:
        df = processed_dfs[ticker]
        df_aligned = df[df['Date'].isin(common_dates_sorted)].copy()
        df_aligned = df_aligned.sort_values('Date').reset_index(drop=True)
        df_aligned['Ticker'] = ticker
        final_dfs.append(df_aligned)
        
    combined_df = pd.concat(final_dfs, ignore_index=True)
    return combined_df, valid_tickers

def normalize_features(
    df: pd.DataFrame, 
    tickers: List[str], 
    split_ratio: float, 
    logger
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Perform z-score normalization on continuous features based on training set statistics.

    Args:
        df: Combined DataFrame of all stocks and features.
        tickers: List of valid stock tickers.
        split_ratio: Train split ratio (first portion of dates).
        logger: Logger instance.

    Returns:
        Tuple[pd.DataFrame, Dict]: Normalized DataFrame and dictionary of mean/std stats per feature per ticker.
    """
    feature_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'Log_Return',
        'RSI', 'MACD', 'MACD_Signal', 'Bollinger_Upper', 'Bollinger_Lower', 'ATR', 'Momentum',
        'Volatility_20', 'Volatility_60'
    ]
    
    # Find split index based on unique dates
    unique_dates = sorted(df['Date'].unique())
    split_idx = int(len(unique_dates) * split_ratio)
    train_dates = unique_dates[:split_idx]
    
    # Store stats for validation/test normalization
    normalization_stats = {}
    
    df_normalized = df.copy()
    for col in feature_cols:
        df_normalized[col] = df_normalized[col].astype(np.float32)
        
    for ticker in tickers:
        ticker_mask = df_normalized['Ticker'] == ticker
        df_ticker = df_normalized[ticker_mask]
        
        # Train mask for this stock
        train_mask = ticker_mask & df_normalized['Date'].isin(train_dates)
        df_train = df_normalized[train_mask]
        
        normalization_stats[ticker] = {}
        
        for col in feature_cols:
            mean_val = df_train[col].mean()
            std_val = df_train[col].std()
            
            # Avoid division by zero
            if pd.isna(std_val) or std_val == 0:
                std_val = 1.0
            if pd.isna(mean_val):
                mean_val = 0.0
                
            normalization_stats[ticker][col] = {
                "mean": float(mean_val),
                "std": float(std_val)
            }
            
            # Normalize
            df_normalized.loc[ticker_mask, col] = (df_ticker[col] - mean_val) / std_val
            
    logger.info(f"Z-score normalized {len(feature_cols)} features using training set stats (per stock).")
    return df_normalized, normalization_stats

def main():
    args = parse_args()
    config = load_config(args.config)
    
    # Init logger
    logger = setup_logger(config['training']['output_dir'], name="feature_builder")
    
    # Process features
    combined_df, valid_tickers = build_features(config, logger)
    
    # Normalize features
    train_split = config['training']['split_ratio'][0]
    df_norm, stats = normalize_features(combined_df, valid_tickers, train_split, logger)
    
    # Drop rows where Target_Return is NaN (usually the very last row for each stock)
    # since they don't have next-day return label
    df_norm = df_norm.dropna(subset=['Target_Return'])
    
    # Save processed datasets
    processed_dir = config['data']['processed_dir']
    metadata_dir = config['data']['metadata_dir']
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(metadata_dir, exist_ok=True)
    
    processed_file = os.path.join(processed_dir, "processed_features.csv")
    df_norm.to_csv(processed_file, index=False)
    logger.info(f"Saved processed features to {processed_file}")
    
    # Save valid tickers metadata
    metadata_file = os.path.join(metadata_dir, "valid_tickers.yaml")
    with open(metadata_file, 'w') as f:
        yaml.safe_dump({"tickers": valid_tickers}, f)
    logger.info(f"Saved valid tickers metadata to {metadata_file}")
    
    # Save stats metadata (optional/for reference)
    stats_file = os.path.join(metadata_dir, "normalization_stats.yaml")
    with open(stats_file, 'w') as f:
        yaml.safe_dump(stats, f)
    logger.info(f"Saved normalization statistics to {stats_file}")

if __name__ == "__main__":
    main()
