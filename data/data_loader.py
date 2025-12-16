import pandas as pd
from pathlib import Path
from typing import Optional, List

def load_companies(base_path: str | Path, limit: int = 50) -> pd.DataFrame:
    """
    Load the companies CSV from the US Stocks Fundamentals dataset and select a subset.

    Args:
        base_path: Path to the directory containing 'companies.csv'.
        limit: Number of companies to select (default: 50).

    Returns:
        DataFrame containing company information (company_id, name_latest, etc.).
    """
    path = Path(base_path) / "companies.csv"
    if not path.exists():
        # Fallback or error if file doesn't exist, but for now we raise
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    
    # In the US Fundamentals dataset, 'name_latest' is usually the company name.
    # 'company_id' is the unique key. 
    # Note: Ticker symbols might not be in a standard 'ticker' column in some versions of this dataset.
    # TODO: If a 'ticker' column is missing, we might need a mapping file or heuristic.
    # For Phase 1, we assume the dataset is standard or we just use the first N rows.
    
    return df.head(limit)

def load_indicators(base_path: str | Path) -> pd.DataFrame:
    """
    Load the indicators CSV from the US Stocks Fundamentals dataset.

    Args:
        base_path: Path to the directory containing 'indicators_by_company.csv'.

    Returns:
        DataFrame containing raw financial indicators.
    """
    path = Path(base_path) / "indicators_by_company.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # This file can be large, so in a real scenario we might read in chunks or use dtypes.
    # For Phase 1 with limited scope, reading full file is acceptable if it fits in memory.
    df = pd.read_csv(path)
    return df

def get_company_indicators(indicators_df: pd.DataFrame, company_id: int) -> pd.DataFrame:
    """
    Retrieve all indicators for a specific company ID.

    Args:
        indicators_df: The DataFrame returned by load_indicators.
        company_id: The ID of the company to filter for.

    Returns:
        DataFrame containing only rows for the specified company.
    """
    return indicators_df[indicators_df['company_id'] == company_id].copy()
