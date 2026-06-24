import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Dict, Any

def compute_indicators(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Compute required price, return, technical, and volatility features.

    Args:
        df: Input DataFrame containing Open, High, Low, Close, Volume.
        config: Configuration dictionary.

    Returns:
        pd.DataFrame: DataFrame with all computed features.
    """
    # Create a copy to avoid modifications to original
    df = df.copy()
    
    # 1. Price Features (already in df)
    # Ensure they are numeric
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 2. Return Features
    df['Daily_Return'] = df['Close'].pct_change()
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # Get parameters from config
    f_config = config['features']
    rsi_win = f_config.get('rsi_window', 14)
    macd_fast = f_config.get('macd_fast', 12)
    macd_slow = f_config.get('macd_slow', 26)
    macd_sig = f_config.get('macd_signal', 9)
    bb_win = f_config.get('bollinger_window', 20)
    atr_win = f_config.get('atr_window', 14)
    mom_win = f_config.get('momentum_window', 10)
    
    # 3. Technical Indicators using pandas-ta
    # RSI
    df['RSI'] = df.ta.rsi(length=rsi_win)
    
    # MACD
    macd_df = df.ta.macd(fast=macd_fast, slow=macd_slow, signal=macd_sig)
    if macd_df is not None:
        # Columns are usually MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
        df['MACD'] = macd_df.iloc[:, 0]
        df['MACD_Signal'] = macd_df.iloc[:, 2]
    else:
        df['MACD'] = 0.0
        df['MACD_Signal'] = 0.0
        
    # Bollinger Bands
    bbands_df = df.ta.bbands(length=bb_win, std=2.0)
    if bbands_df is not None:
        # Columns are usually BBL_20_2.0, BBM_20_2.0, BBU_20_2.0, BBD_20_2.0, BBP_20_2.0
        df['Bollinger_Upper'] = bbands_df.iloc[:, 2]
        df['Bollinger_Lower'] = bbands_df.iloc[:, 0]
    else:
        df['Bollinger_Upper'] = df['Close']
        df['Bollinger_Lower'] = df['Close']
        
    # ATR
    df['ATR'] = df.ta.atr(length=atr_win)
    
    # Momentum
    df['Momentum'] = df.ta.mom(length=mom_win)
    
    # 4. Volatility Features (Rolling standard deviation of daily return)
    vol_win_short = f_config.get('rolling_vol_window', 20)
    vol_win_long = f_config.get('rolling_vol_long_window', 60)
    df['Volatility_20'] = df['Daily_Return'].rolling(window=vol_win_short).std()
    df['Volatility_60'] = df['Daily_Return'].rolling(window=vol_win_long).std()
    
    return df
