import torch
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Tuple
from torch.utils.data import DataLoader
from src.models.graph_transformer import SpatioTemporalGraphTransformer
from src.utils.metrics import calculate_metrics

class ModelEvaluator:
    """Evaluator class for generating predictions and calculating performance metrics."""
    def __init__(
        self,
        model: SpatioTemporalGraphTransformer,
        device: torch.device,
        tickers: List[str],
        unique_dates: List[Any],
        lookback_window: int = 60
    ):
        self.model = model
        self.device = device
        self.tickers = tickers
        self.unique_dates = unique_dates
        self.lookback_window = lookback_window
        self.start_idx = lookback_window - 1

    def evaluate(
        self, 
        dataloader: DataLoader, 
        split_offset: int, 
        split_name: str = "Test"
    ) -> Tuple[Dict[str, float], pd.DataFrame]:
        """Run inference on the dataloader and calculate metrics.

        Args:
            dataloader: DataLoader containing evaluation dataset (must have shuffle=False).
            split_offset: Index offset in unique_dates for the first sample in this split.
            split_name: Name of the split (e.g. Validation, Test).

        Returns:
            Tuple[Dict[str, float], pd.DataFrame]: 
                - Calculated metrics dictionary.
                - DataFrame of predictions for saving.
        """
        self.model.eval()
        
        all_true_returns = []
        all_pred_returns = []
        all_true_dirs = []
        all_pred_dir_logits = []
        
        prediction_rows = []
        sample_counter = 0
        
        with torch.no_grad():
            for feats, adjs, target_rets, target_dirs in dataloader:
                # Move to device
                feats = feats.to(self.device)
                adjs = adjs.to(self.device)
                
                # Forward pass
                pred_rets, pred_dir_logits = self.model(feats, adjs)
                
                # Move outputs to CPU numpy arrays
                pred_rets_np = pred_rets.cpu().numpy()
                pred_dir_logits_np = pred_dir_logits.cpu().numpy()
                
                target_rets_np = target_rets.numpy()
                target_dirs_np = target_dirs.numpy()
                
                batch_size, num_stocks = target_rets_np.shape
                
                # Accumulate for metrics calculation
                all_true_returns.append(target_rets_np.flatten())
                all_pred_returns.append(pred_rets_np.flatten())
                all_true_dirs.append(target_dirs_np.flatten())
                all_pred_dir_logits.append(pred_dir_logits_np.flatten())
                
                # Map to dates and tickers for prediction df
                for b in range(batch_size):
                    # For time-series, sample indices are sequential
                    seq_idx = self.start_idx + split_offset + sample_counter + b
                    date_val = self.unique_dates[seq_idx]
                    
                    for i in range(num_stocks):
                        prediction_rows.append({
                            "Date": date_val,
                            "Ticker": self.tickers[i],
                            "True_Return": float(target_rets_np[b, i]),
                            "Pred_Return": float(pred_rets_np[b, i]),
                            "True_Direction": int(target_dirs_np[b, i]),
                            "Pred_Direction_Logit": float(pred_dir_logits_np[b, i])
                        })
                
                sample_counter += batch_size

        # Flatten all predictions and targets
        y_true_ret = np.concatenate(all_true_returns)
        y_pred_ret = np.concatenate(all_pred_returns)
        y_true_dir = np.concatenate(all_true_dirs)
        y_pred_dir_logits = np.concatenate(all_pred_dir_logits)
        
        # Calculate metrics
        metrics = calculate_metrics(y_true_ret, y_pred_ret, y_true_dir, y_pred_dir_logits)
        
        # Create predictions DataFrame
        pred_df = pd.DataFrame(prediction_rows)
        
        return metrics, pred_df
