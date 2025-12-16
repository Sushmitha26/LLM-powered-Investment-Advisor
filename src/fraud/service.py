from dataclasses import dataclass
from typing import Optional, List
import pandas as pd
from pathlib import Path
import os

from src.fraud.data_loader import download_ticker_data, save_raw_data
from src.fraud.features import compute_fraud_features
from src.fraud.models import train_detect_anomalies
from src.fraud.labels import add_pump_labels

@dataclass
class FraudResult:
    ticker: str
    start: str
    end: str
    total_points: int
    total_anomalies: int
    anomaly_ratio: float
    anomalies_df: pd.DataFrame
    pump_start: Optional[str] = None
    pump_end: Optional[str] = None
    in_pump_window_count: Optional[int] = None
    precision_window: Optional[float] = None
    recall_window: Optional[float] = None

def run_fraud_analysis_for_ticker(
    ticker: str,
    start: str,
    end: str,
    pump_start: Optional[str] = None,
    pump_end: Optional[str] = None,
    use_cache: bool = True,
    project_root_override: Optional[Path] = None
) -> FraudResult:
    """
    Run the complete fraud analysis pipeline for a single ticker.

    Args:
        ticker: Ticker symbol (e.g., 'JAMN').
        start: Start date string.
        end: End date string.
        pump_start: Optional start date of known pump window.
        pump_end: Optional end date of known pump window.
        use_cache: If True, load existing anomalies CSV if available.
        project_root_override: Optional override for project root path (useful for scripts vs imports).

    Returns:
        FraudResult dataclass containing metrics and result DataFrame.
    """
    if project_root_override:
        root = project_root_override
    else:
        # Infer project root from this file location: src/fraud/service.py -> ../.. -> root
        root = Path(__file__).resolve().parent.parent.parent
        
    output_dir = root / "data" / "outputs" / "fraud"
    output_path = output_dir / f"{ticker}_anomalies.csv"
    
    # 1. Check Cache
    if use_cache and output_path.exists():
        print(f"Loading cached analysis for {ticker} from {output_path}")
        results = pd.read_csv(output_path, index_col=0, parse_dates=True)
    else:
        print(f"Running analysis for {ticker}...")
        
        # 2. Ingest
        df = download_ticker_data(ticker, start, end)
        if df.empty:
            # Return empty result if download fails
            return FraudResult(
                ticker=ticker,
                start=start,
                end=end,
                total_points=0,
                total_anomalies=0,
                anomaly_ratio=0.0,
                anomalies_df=pd.DataFrame(),
                pump_start=pump_start,
                pump_end=pump_end,
                in_pump_window_count=None,
                precision_window=None,
                recall_window=None
            )
            
        # Optional: Save raw data
        # save_raw_data(df, ticker)

        # 3. Features
        df_feats = compute_fraud_features(df)
        
        # 4. Model
        # Using Z-score threshold logic implemented in train_detect_anomalies
        results = train_detect_anomalies(df_feats, model_type="isolation_forest", contamination=0.05)
        
        # 5. Rule-Based Pump Flag
        # Rule: Daily Return > 40% AND Volume Z-Score (20d) > 3.0
        PUMP_RETURN_THRESHOLD = 0.4
        PUMP_VOL_Z_THRESHOLD = 3.0
        
        if 'return' in results.columns and 'vol_zscore_20d' in results.columns:
            results['is_rule_pump'] = (
                (results['return'] > PUMP_RETURN_THRESHOLD) &
                (results['vol_zscore_20d'] > PUMP_VOL_Z_THRESHOLD)
            ).astype(int)
        else:
            results['is_rule_pump'] = 0
        
        # 6. Save Cache
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path)
        print(f"Saved analysis to {output_path}")

    # Compute Metrics
    total_points = len(results)
    total_anomalies = int(results['is_anomaly'].sum()) if total_points > 0 else 0
    anomaly_ratio = (total_anomalies / total_points) if total_points > 0 else 0.0
    
    in_pump_window_count = None
    precision_window = None
    recall_window = None
    
    if pump_start and pump_end and not results.empty:
        # Filter rows within pump window
        mask = (results.index >= pump_start) & (results.index <= pump_end)
        pump_days = mask.sum()
        anomalies_in_window = results.loc[mask, 'is_anomaly'].sum()
        in_pump_window_count = int(anomalies_in_window)
        
        if total_anomalies > 0:
            precision_window = anomalies_in_window / total_anomalies
            
        if pump_days > 0:
            recall_window = anomalies_in_window / pump_days

    return FraudResult(
        ticker=ticker,
        start=start,
        end=end,
        total_points=total_points,
        total_anomalies=total_anomalies,
        anomaly_ratio=anomaly_ratio,
        anomalies_df=results,
        pump_start=pump_start,
        pump_end=pump_end,
        in_pump_window_count=in_pump_window_count,
        precision_window=precision_window,
        recall_window=recall_window
    )
