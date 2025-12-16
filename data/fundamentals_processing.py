import pandas as pd
import numpy as np
from typing import Dict, Optional

def extract_time_series(company_indicators: pd.DataFrame, indicator_name: str) -> pd.Series:
    """
    Extract a time series for a specific indicator (e.g., 'Revenues').
    
    Args:
        company_indicators: DataFrame of indicators for a single company.
        indicator_name: The name of the indicator to extract (matches 'indicator_id').
        
    Returns:
        pd.Series indexed by year (int) with values (float). Returns empty Series if not found.
    """
    # Filter for the specific indicator
    row = company_indicators[company_indicators['indicator_id'] == indicator_name]
    if row.empty:
        return pd.Series(dtype=float)
    
    # Columns like "n_2010", "n_2011", ... represent values for those years.
    # We identify columns that match this pattern.
    year_cols = [col for col in row.columns if col.startswith("n_") and col[2:].isdigit()]
    
    if not year_cols:
        return pd.Series(dtype=float)
        
    # Extract values from the first (and likely only) row found
    values = row[year_cols].iloc[0]
    
    # Convert index to integers (years) and ensure values are numeric
    try:
        years = [int(col.replace("n_", "")) for col in values.index]
        data = pd.to_numeric(values.values, errors='coerce')
        series = pd.Series(data, index=years).dropna().sort_index()
        return series
    except Exception as e:
        # TODO: Log error or handle specific parsing issues
        return pd.Series(dtype=float)

def extract_key_indicators(company_indicators: pd.DataFrame) -> Dict[str, pd.Series]:
    """
    Extract key financial metrics required for analysis.
    
    Args:
        company_indicators: DataFrame of indicators for a single company.
        
    Returns:
        Dictionary mapping internal keys (e.g., 'revenue') to time-series Series.
    """
    # Mapping from our internal keys to likely XBRL tag names in the dataset.
    # TODO: Verify these tag names against the specific version of the dataset.
    # Common tags: 'Revenues', 'NetIncomeLoss', 'Liabilities', 'StockholdersEquity'.
    key_mapping = {
        'revenue': ['Revenues', 'RevenueFromContractWithCustomerExcludingAssessedTax'],
        'net_income': ['NetIncomeLoss', 'NetIncome'],
        'total_liabilities': ['Liabilities'],
        'total_equity': ['StockholdersEquity', 'Equity']
    }
    
    results = {}
    
    for key, candidates in key_mapping.items():
        series = pd.Series(dtype=float)
        for tag in candidates:
            extracted = extract_time_series(company_indicators, tag)
            if not extracted.empty:
                series = extracted
                break
        results[key] = series
        
    return results

def compute_financial_ratios(indicators: Dict[str, pd.Series]) -> Dict[str, float]:
    """
    Compute derived financial ratios/metrics from raw time series.
    
    Args:
        indicators: Dictionary of time-series (output of extract_key_indicators).
        
    Returns:
        Dictionary of scalar metrics (e.g., 'revenue_cagr', 'debt_to_equity').
    """
    metrics = {
        "revenue_cagr": np.nan,
        "debt_to_equity": np.nan,
        "net_margin": np.nan,
        "roe": np.nan
    }
    
    # Helper to get latest valid value
    def get_latest(series):
        if series.empty: return np.nan
        return series.iloc[-1]
    
    # 1. Revenue CAGR (Compound Annual Growth Rate)
    rev = indicators.get('revenue', pd.Series(dtype=float))
    if len(rev) >= 2:
        start_val = rev.iloc[0]
        end_val = rev.iloc[-1]
        years = rev.index[-1] - rev.index[0]
        if start_val > 0 and years > 0:
            metrics["revenue_cagr"] = (end_val / start_val) ** (1 / years) - 1

    # 2. Debt to Equity (Liabilities / Equity)
    liab = get_latest(indicators.get('total_liabilities', pd.Series(dtype=float)))
    equity = get_latest(indicators.get('total_equity', pd.Series(dtype=float)))
    if pd.notna(liab) and pd.notna(equity) and equity != 0:
        metrics["debt_to_equity"] = liab / equity

    # 3. Net Margin (Net Income / Revenue) - using latest year
    net_income = get_latest(indicators.get('net_income', pd.Series(dtype=float)))
    revenue_latest = get_latest(rev)
    if pd.notna(net_income) and pd.notna(revenue_latest) and revenue_latest != 0:
        metrics["net_margin"] = net_income / revenue_latest

    # 4. ROE (Net Income / Equity)
    if pd.notna(net_income) and pd.notna(equity) and equity != 0:
        metrics["roe"] = net_income / equity
        
    return metrics
