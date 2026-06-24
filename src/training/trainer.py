import os
import torch
import numpy as np
from typing import Dict, List, Tuple, Any
from torch.utils.data import DataLoader
from src.models.graph_transformer import SpatioTemporalGraphTransformer
from src.models.loss import CombinedLoss

class ModelTrainer:
    """Trainer class for training and validating the Spatio-Temporal Graph Transformer."""
    def __init__(
        self,
        model: SpatioTemporalGraphTransformer,
        optimizer: torch.optim.Optimizer,
        criterion: CombinedLoss,
        device: torch.device,
        logger,
        output_dir: str = "outputs"
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.logger = logger
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
        self.best_model_path = os.path.join(output_dir, "best_model.pt")

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float, float, float]:
        """Train model for a single epoch.

        Returns:
            Tuple[float, float, float, float]: Average (total_loss, mse_loss, dir_loss, graph_loss) for the epoch.
        """
        self.model.train()
        epoch_losses = []
        epoch_mse = []
        epoch_dir = []
        epoch_graph = []
        
        for feats, adjs, target_rets, target_dirs in dataloader:
            # Move data to device
            feats = feats.to(self.device)
            adjs = adjs.to(self.device)
            target_rets = target_rets.to(self.device)
            target_dirs = target_dirs.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            pred_rets, pred_dir_logits = self.model(feats, adjs)
            
            # Compute loss
            loss, mse, bce, graph = self.criterion(
                pred_rets, target_rets, pred_dir_logits, target_dirs, adjs
            )
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            epoch_losses.append(loss.item())
            epoch_mse.append(mse.item())
            epoch_dir.append(bce.item())
            epoch_graph.append(graph.item())
            
        return (
            float(np.mean(epoch_losses)),
            float(np.mean(epoch_mse)),
            float(np.mean(epoch_dir)),
            float(np.mean(epoch_graph))
        )

    def validate(self, dataloader: DataLoader) -> Tuple[float, float, float, float]:
        """Validate model.

        Returns:
            Tuple[float, float, float, float]: Average (total_loss, mse_loss, dir_loss, graph_loss) for validation set.
        """
        self.model.eval()
        epoch_losses = []
        epoch_mse = []
        epoch_dir = []
        epoch_graph = []
        
        with torch.no_grad():
            for feats, adjs, target_rets, target_dirs in dataloader:
                feats = feats.to(self.device)
                adjs = adjs.to(self.device)
                target_rets = target_rets.to(self.device)
                target_dirs = target_dirs.to(self.device)
                
                pred_rets, pred_dir_logits = self.model(feats, adjs)
                
                loss, mse, bce, graph = self.criterion(
                    pred_rets, target_rets, pred_dir_logits, target_dirs, adjs
                )
                
                epoch_losses.append(loss.item())
                epoch_mse.append(mse.item())
                epoch_dir.append(bce.item())
                epoch_graph.append(graph.item())
                
        return (
            float(np.mean(epoch_losses)),
            float(np.mean(epoch_mse)),
            float(np.mean(epoch_dir)),
            float(np.mean(epoch_graph))
        )

    def fit(
        self, 
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        epochs: int = 100
    ) -> Dict[str, List[float]]:
        """Fit model across multiple epochs.

        Args:
            train_loader: DataLoader containing training data.
            val_loader: DataLoader containing validation data.
            epochs: Number of epochs to train.

        Returns:
            Dict[str, List[float]]: Training and validation loss histories.
        """
        history = {
            "train_loss": [], "train_mse": [], "train_dir": [], "train_graph": [],
            "val_loss": [], "val_mse": [], "val_dir": [], "val_graph": []
        }
        
        best_val_loss = float('inf')
        
        self.logger.info("Starting training loop...")
        
        for epoch in range(1, epochs + 1):
            train_loss, train_mse, train_dir, train_graph = self.train_epoch(train_loader)
            val_loss, val_mse, val_dir, val_graph = self.validate(val_loader)
            
            # Save history
            history["train_loss"].append(train_loss)
            history["train_mse"].append(train_mse)
            history["train_dir"].append(train_dir)
            history["train_graph"].append(train_graph)
            
            history["val_loss"].append(val_loss)
            history["val_mse"].append(val_mse)
            history["val_dir"].append(val_dir)
            history["val_graph"].append(val_graph)
            
            # Print epoch logs
            self.logger.info(
                f"Epoch {epoch:03d}/{epochs:03d} | "
                f"Train Loss: {train_loss:.6f} (MSE: {train_mse:.6f}, Dir: {train_dir:.6f}, Graph: {train_graph:.6f}) | "
                f"Val Loss: {val_loss:.6f} (MSE: {val_mse:.6f}, Dir: {val_dir:.6f}, Graph: {val_graph:.6f})"
            )
            
            # Checkpoint: Save best model based on validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.best_model_path)
                self.logger.info(f"--> Saved new best model checkpoint to {self.best_model_path} with Val Loss: {val_loss:.6f}")
                
        self.logger.info("Training complete.")
        return history
