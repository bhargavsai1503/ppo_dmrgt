import os
import sys
import argparse
import yaml
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
from torch.utils.data import DataLoader

# Add project root to sys.path to enable importing the 'src' module when run directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.seed import set_seed
from src.utils.logger import setup_logger
from src.preprocessing.download_data import download_ticker_data
from src.preprocessing.feature_builder import build_features, normalize_features
from src.graph.graph_builder import build_all_graphs
from src.preprocessing.dataset import TemporalGraphDataset
from src.models.graph_transformer import SpatioTemporalGraphTransformer
from src.models.loss import CombinedLoss
from src.training.trainer import ModelTrainer
from src.training.evaluator import ModelEvaluator

def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate the PPO-DMRGT prediction framework.")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file.")
    parser.add_argument("--force-download", action="store_true", help="Force redownload raw data.")
    parser.add_argument("--force-process", action="store_true", help="Force re-feature engineering.")
    return parser.parse_args()

def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_pipeline(config_path: str, force_download: bool = False, force_process: bool = False):
    config = load_config(config_path)
    
    # 1. Setup seed, logger, outputs
    output_dir = config['training'].get('output_dir', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    
    logger = setup_logger(output_dir, name="train_pipeline")
    logger.info("Initializing PPO-DMRGT Prediction Framework Pipeline...")
    
    set_seed(config['training'].get('seed', 42))
    
    # 2. Check and Download Raw Data
    raw_dir = config['data']['raw_dir']
    tickers = config['data']['tickers']
    start_date = config['data']['start_date']
    end_date = config['data'].get('end_date')
    
    os.makedirs(raw_dir, exist_ok=True)
    raw_files_missing = any(not os.path.exists(os.path.join(raw_dir, f"{t}.csv")) for t in tickers)
    
    if raw_files_missing or force_download:
        logger.info("Downloading raw data from yfinance...")
        for ticker in tickers:
            df = download_ticker_data(ticker, start_date, end_date)
            if not df.empty and len(df) > 0:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.reset_index()[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
                df = df.interpolate(method='linear').bfill().ffill()
                df.to_csv(os.path.join(raw_dir, f"{ticker}.csv"), index=False)
        logger.info("Raw data download completed.")
    else:
        logger.info("Raw files already exist. Skipping download.")
        
    # 3. Check and Process Features
    processed_dir = config['data']['processed_dir']
    metadata_dir = config['data']['metadata_dir']
    processed_file = os.path.join(processed_dir, "processed_features.csv")
    
    if not os.path.exists(processed_file) or force_process:
        logger.info("Computing features, indicators, and normalizations...")
        combined_df, valid_tickers = build_features(config, logger)
        train_split = config['training']['split_ratio'][0]
        df_norm, stats = normalize_features(combined_df, valid_tickers, train_split, logger)
        df_norm = df_norm.dropna(subset=['Target_Return'])
        
        os.makedirs(processed_dir, exist_ok=True)
        os.makedirs(metadata_dir, exist_ok=True)
        
        df_norm.to_csv(processed_file, index=False)
        with open(os.path.join(metadata_dir, "valid_tickers.yaml"), 'w') as f:
            yaml.safe_dump({"tickers": valid_tickers}, f)
        with open(os.path.join(metadata_dir, "normalization_stats.yaml"), 'w') as f:
            yaml.safe_dump(stats, f)
        logger.info("Feature engineering and normalization completed.")
    else:
        logger.info("Processed features file exists. Loading from cache.")
        df_norm = pd.read_csv(processed_file, parse_dates=['Date'])
        with open(os.path.join(metadata_dir, "valid_tickers.yaml"), 'r') as f:
            valid_tickers = yaml.safe_load(f)["tickers"]
            
    # 4. Create Fused Adjacency Matrices
    logger.info("Building dynamic multi-relation graphs...")
    fused_graphs = build_all_graphs(df_norm, valid_tickers, config, logger)
    
    # 5. Build Tensors for PyTorch Dataset
    logger.info("Preparing PyTorch Tensors...")
    unique_dates = sorted(df_norm['Date'].unique())
    
    # Feature columns list
    feature_cols = [
        'Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'Log_Return',
        'RSI', 'MACD', 'MACD_Signal', 'Bollinger_Upper', 'Bollinger_Lower', 'ATR', 'Momentum',
        'Volatility_20', 'Volatility_60'
    ]
    
    feat_tensors = []
    for col in feature_cols:
        pivot_col = df_norm.pivot(index='Date', columns='Ticker', values=col).sort_index()
        feat_tensors.append(torch.tensor(pivot_col.values, dtype=torch.float32))
    features_tensor = torch.stack(feat_tensors, dim=-1) # (num_dates, num_stocks, feature_dim)
    
    targets_pivot = df_norm.pivot(index='Date', columns='Ticker', values='Target_Return').sort_index()
    targets_tensor = torch.tensor(targets_pivot.values, dtype=torch.float32) # (num_dates, num_stocks)
    
    directions_pivot = df_norm.pivot(index='Date', columns='Ticker', values='Target_Direction').sort_index()
    directions_tensor = torch.tensor(directions_pivot.values, dtype=torch.long) # (num_dates, num_stocks)
    
    adjacency_tensor = torch.tensor(fused_graphs, dtype=torch.float32) # (num_dates, num_stocks, num_stocks)
    
    # 6. Train, Validation, Test Splits
    split_ratio = config['training']['split_ratio']
    num_dates = len(unique_dates)
    lookback_window = config['features']['lookback_window']
    
    train_end = int(num_dates * split_ratio[0])
    val_end = int(num_dates * (split_ratio[0] + split_ratio[1]))
    
    logger.info(f"Dataset stats: Total dates = {num_dates}, Num stocks = {len(valid_tickers)}")
    logger.info(f"Split boundaries: Train index: 0 to {train_end}, Val: {train_end} to {val_end}, Test: {val_end} to {num_dates}")
    
    # Create datasets with overlap for lookback
    train_dataset = TemporalGraphDataset(
        features=features_tensor[0 : train_end],
        adjacency=adjacency_tensor[0 : train_end],
        target_returns=targets_tensor[0 : train_end],
        target_directions=directions_tensor[0 : train_end],
        lookback_window=lookback_window
    )
    
    val_dataset = TemporalGraphDataset(
        features=features_tensor[train_end - lookback_window + 1 : val_end],
        adjacency=adjacency_tensor[train_end - lookback_window + 1 : val_end],
        target_returns=targets_tensor[train_end - lookback_window + 1 : val_end],
        target_directions=directions_tensor[train_end - lookback_window + 1 : val_end],
        lookback_window=lookback_window
    )
    
    test_dataset = TemporalGraphDataset(
        features=features_tensor[val_end - lookback_window + 1 : ],
        adjacency=adjacency_tensor[val_end - lookback_window + 1 : ],
        target_returns=targets_tensor[val_end - lookback_window + 1 : ],
        target_directions=directions_tensor[val_end - lookback_window + 1 : ],
        lookback_window=lookback_window
    )
    
    batch_size = config['training']['batch_size']
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}, Test samples: {len(test_dataset)}")
    
    # 7. Model, Optimizer, Loss Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using computational device: {device}")
    
    model = SpatioTemporalGraphTransformer(
        feature_dim=len(feature_cols),
        embed_dim=config['model']['embed_dim'],
        num_heads=config['model']['num_heads'],
        num_layers=config['model']['num_layers'],
        dropout=config['model']['dropout']
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config['training']['learning_rate']))
    criterion = CombinedLoss()
    
    # 8. Train the model
    trainer = ModelTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        logger=logger,
        output_dir=output_dir
    )
    
    epochs = config['training']['epochs']
    history = trainer.fit(train_loader, val_loader, epochs=epochs)
    
    # 9. Plot and Save Loss Curves
    logger.info("Saving training/validation loss curves...")
    # Plot total loss
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), history["train_loss"], label="Train Loss")
    plt.plot(range(1, epochs + 1), history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Combined Loss History")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "training_loss.png"))
    plt.close()
    
    # Plot validation loss specifically
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, epochs + 1), history["val_loss"], label="Val Loss", color='orange')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Validation Loss History")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "validation_loss.png"))
    plt.close()
    
    # 10. Load best model checkpoint for evaluation
    best_model_path = os.path.join(output_dir, "best_model.pt")
    logger.info(f"Loading best model from {best_model_path} for final evaluation...")
    model.load_state_dict(torch.load(best_model_path))
    
    # 11. Final evaluation on Validation and Test sets
    evaluator = ModelEvaluator(
        model=model,
        device=device,
        tickers=valid_tickers,
        unique_dates=unique_dates,
        lookback_window=lookback_window
    )
    
    val_metrics, _ = evaluator.evaluate(val_loader, split_offset=train_end - lookback_window + 1, split_name="Val")
    test_metrics, predictions_df = evaluator.evaluate(test_loader, split_offset=val_end - lookback_window + 1, split_name="Test")
    
    logger.info(f"\n--- Final Test Metrics ---")
    for k, v in test_metrics.items():
        logger.info(f"{k}: {v:.6f}")
        
    # Save metrics JSON
    metrics_file = os.path.join(output_dir, "metrics.json")
    all_metrics = {
        "val": val_metrics,
        "test": test_metrics
    }
    with open(metrics_file, 'w') as f:
        json.dump(all_metrics, f, indent=4)
    logger.info(f"Saved metrics JSON to {metrics_file}")
    
    # Save predictions CSV
    predictions_file = os.path.join(output_dir, "predictions.csv")
    predictions_df.to_csv(predictions_file, index=False)
    logger.info(f"Saved predictions CSV to {predictions_file}")
    
    # 12. Save experiment summary txt
    summary_file = os.path.join(output_dir, "experiment_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("PPO-DMRGT Phase 1 Experiment Summary\n")
        f.write("======================================\n\n")
        f.write(f"Constituents count: {len(valid_tickers)}\n")
        f.write(f"Total dates: {len(unique_dates)}\n")
        f.write(f"Features dimension: {len(feature_cols)}\n")
        f.write(f"Lookback window: {lookback_window}\n\n")
        f.write("Model Hyperparameters:\n")
        f.write(f" - Embedding Dim: {config['model']['embed_dim']}\n")
        f.write(f" - Attention Heads: {config['model']['num_heads']}\n")
        f.write(f" - Layers: {config['model']['num_layers']}\n")
        f.write(f" - Dropout: {config['model']['dropout']}\n\n")
        f.write("Evaluation Results (Validation Split):\n")
        for k, v in val_metrics.items():
            f.write(f" - {k}: {v:.6f}\n")
        f.write("\nEvaluation Results (Test Split):\n")
        for k, v in test_metrics.items():
            f.write(f" - {k}: {v:.6f}\n")
            
    logger.info(f"Saved experiment summary to {summary_file}")
    logger.info("Prediction framework pipeline execution complete!")

def main():
    args = parse_args()
    run_pipeline(args.config, args.force_download, args.force_process)

if __name__ == "__main__":
    main()
