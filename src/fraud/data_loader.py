import yfinance as yf
import pandas as pd
from pathlib import Path
import os

def download_ticker_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download daily OHLCV data for a ticker from yfinance.

    Args:
        ticker: Ticker symbol (e.g. 'JAMN').
        start: Start date 'YYYY-MM-DD'.
        end: End date 'YYYY-MM-DD'.

    Returns:
        DataFrame with Open, High, Low, Close, Volume.
    """
    print(f"Downloading {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end, progress=False)
    
    if df.empty:
        print(f"Warning: No data found for {ticker}")
        return pd.DataFrame()

    # Flatten MultiIndex columns if present (common in recent yfinance)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Basic cleaning
    df = clean_data(df)
    
    return df

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the DataFrame: drop NaNs, ensure numeric types, sort by index.

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    # Ensure numeric columns
    cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna()
    df = df.sort_index()
    return df

def save_raw_data(df: pd.DataFrame, ticker: str, output_dir: str = "data/processed/fraud") -> None:
    """
    Save the cleaned DataFrame to CSV.

    Args:
        df: Cleaned DataFrame.
        ticker: Ticker symbol.
        output_dir: Directory to save the CSV.
    """
    if df.empty:
        return
        
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    
    file_path = path / f"{ticker}.csv"
    df.to_csv(file_path)
    print(f"Saved cleaned data to {file_path}")

