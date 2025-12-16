import pandas as pd
import numpy as np
from typing import Dict, Union

class InvestmentScoringModel:
    """
    A baseline rule-based model to score long-term investment quality.
    """

    def __init__(self):
        # Define simple weights for our criteria
        self.weights = {
            "revenue_cagr": 0.4,
            "net_margin": 0.3,
            "debt_to_equity": 0.3
        }

    def compute_score(self, fundamentals: Union[Dict, pd.Series]) -> float:
        """
        Compute a 0-100 financial health score based on fundamentals.

        Args:
            fundamentals: Dictionary or Series with keys:
                          'revenue_cagr', 'net_margin', 'debt_to_equity'.

        Returns:
            Float score between 0 and 100.
        """
        # Extract metrics, defaulting to 0.0 if missing
        rev_cagr = fundamentals.get("revenue_cagr", 0.0)
        net_margin = fundamentals.get("net_margin", 0.0)
        d_to_e = fundamentals.get("debt_to_equity", 100.0) # Default to high debt if missing to penalize

        # Normalize metrics to a 0-1 scale (approximate heuristics)
        
        # 1. Revenue Growth: Target > 10% (0.10) => Score 1.0. Negative => 0.0.
        score_growth = np.clip(rev_cagr / 0.10, 0, 1)
        
        # 2. Net Margin: Target > 20% (0.20) => Score 1.0.
        score_margin = np.clip(net_margin / 0.20, 0, 1)
        
        # 3. Debt to Equity: Target < 0.5 => Score 1.0. High debt (>2.0) => Score 0.0.
        # Inverse relationship: Lower is better.
        # Linear decay from 0.5 (good) to 2.0 (bad).
        if d_to_e <= 0.5:
            score_debt = 1.0
        elif d_to_e >= 2.0:
            score_debt = 0.0
        else:
            score_debt = 1.0 - ((d_to_e - 0.5) / (1.5))

        # Weighted Sum
        final_score = (
            self.weights["revenue_cagr"] * score_growth +
            self.weights["net_margin"] * score_margin +
            self.weights["debt_to_equity"] * score_debt
        ) * 100

        # TODO: Phase 2 - Replace this logic with a trained ML model (e.g., Random Forest)
        
        return round(final_score, 1)

    def explain_score(self, fundamentals: Union[Dict, pd.Series]) -> str:
        """
        Provide a human-readable explanation of the score.
        """
        rev_cagr = fundamentals.get("revenue_cagr", 0.0)
        net_margin = fundamentals.get("net_margin", 0.0)
        d_to_e = fundamentals.get("debt_to_equity", 0.0)

        parts = []
        
        # Growth explanation
        if rev_cagr > 0.10:
            parts.append("strong revenue growth")
        elif rev_cagr > 0.0:
            parts.append("moderate growth")
        else:
            parts.append("declining revenue")
            
        # Margin explanation
        if net_margin > 0.15:
            parts.append("healthy profit margins")
        elif net_margin > 0.05:
            parts.append("stable margins")
        else:
            parts.append("thin or negative margins")
            
        # Debt explanation
        if d_to_e < 0.5:
            parts.append("very low debt")
        elif d_to_e > 1.5:
            parts.append("high leverage")
        else:
            parts.append("manageable debt levels")
            
        explanation = "The company shows " + ", ".join(parts) + "."
        return explanation
