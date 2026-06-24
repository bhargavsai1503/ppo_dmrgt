import os
import argparse
import yaml
import yfinance as yf
import pandas as pd
from typing import Dict, Any, List

def parse_args():
    parser = argparse.ArgumentParser(description="Download historical data for NIFTY 50 constituents.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file.")
    return parser.parse_args()

def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def download_ticker_data(ticker: str, start_date: str, end_date: str = None) -> pd.DataFrame:
    """Download daily data for a single ticker using yfinance.

    Args:
        ticker: The stock ticker symbol.
        start_date: Start date string (YYYY-MM-DD).
        end_date: End date string (YYYY-MM-DD), default is None (latest).

    Returns:
        pd.DataFrame: Dataframe containing downloaded stock data.
    """
    print(f"Downloading data for {ticker} from {start_date}...")
    try:
        # Download data
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        return df
    except Exception as e:
        print(f"Error downloading data for {ticker}: {str(e)}")
        return pd.DataFrame()

def main():
    args = parse_args()
    config = load_config(args.config)
    
    data_config = config['data']
    tickers: List[str] = data_config['tickers']
    start_date: str = data_config['start_date']
    end_date: str = data_config.get('end_date') # can be null
    raw_dir: str = data_config['raw_dir']
    
    # Ensure raw directory exists
    os.makedirs(raw_dir, exist_ok=True)
    
    successful_downloads = 0
    failed_downloads = []
    
    for ticker in tickers:
        df = download_ticker_data(ticker, start_date, end_date)
        if not df.empty and len(df) > 0:
            # Flatten multi-index columns if yfinance downloads them that way
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # Reset index to make Date a column
            df = df.reset_index()
            
            # Required fields: Date, Open, High, Low, Close, Volume
            required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            if all(col in df.columns for col in required_cols):
                # Standardize column naming
                df = df[required_cols]
                
                # Check for NaN and handle
                if df.isnull().any().any():
                    print(f"Warning: Ticker {ticker} data contains missing values. Interpolating...")
                    df = df.interpolate(method='linear').bfill().ffill()
                
                output_path = os.path.join(raw_dir, f"{ticker}.csv")
                df.to_csv(output_path, index=False)
                print(f"Saved {ticker} data to {output_path} ({len(df)} rows)")
                successful_downloads += 1
            else:
                print(f"Error: Downloaded data for {ticker} is missing required columns: {df.columns.tolist()}")
                failed_downloads.append(ticker)
        else:
            print(f"Error: Empty dataframe returned for {ticker}")
            failed_downloads.append(ticker)
            
    print("\n--- Download Summary ---")
    print(f"Total tickers processed: {len(tickers)}")
    print(f"Successfully downloaded and saved: {successful_downloads}")
    if failed_downloads:
        print(f"Failed downloads: {', '.join(failed_downloads)}")
    else:
        print("All downloads completed successfully!")

if __name__ == "__main__":
    main()
