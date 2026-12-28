from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassAccuracy
from tqdm.auto import tqdm

from src.logger import logger


class TrainingLoop:
    """Class that handles the training loop."""

    def __init__(
        self,
        model: torch.nn.Module,
        loss_fn: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        accuracy_fn: MulticlassAccuracy,
        device: torch.device,
        model_save_path: str | Path = "best_fermi_model.pth",
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.accuracy_fn = accuracy_fn.to(device)
        self.device = device
        self.model_save_path = Path(model_save_path)

        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)

        self.train_losses: list[float] = []
        self.val_losses: list[float] = []
        self.learning_rates: list[float] = []

    def train_step(self, data_loader: DataLoader[Any]) -> float:
        """Performs a training step with model trying to learn on data_loader."""
        train_loss, train_acc = 0, 0
        self.accuracy_fn.reset()
        self.model.train()

        for x, y in data_loader:
            # Put data to target device
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

            # Forward pass
            y_pred = self.model(x)

            # Calculate loss and accuracy (per batch)
            loss = self.loss_fn(y_pred, y)
            train_loss += loss.item()
            self.accuracy_fn.update(y_pred, y)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        # Average training loss and accuracy
        train_loss /= len(data_loader)
        train_acc = self.accuracy_fn.compute().item()
        self.accuracy_fn.reset()

        logger.debug(f"Train loss: {train_loss:.5f} | Train acc: {train_acc:.2%}")

        return train_loss

    def validation_step(self, data_loader: DataLoader[Any]) -> float:
        """Performs a validation loop step on model going over data_loader."""
        val_loss, val_acc = 0, 0
        self.accuracy_fn.reset()
        self.model.eval()

        with torch.inference_mode():
            for X_val, y_val in data_loader:
                # Send data to target device
                X_val, y_val = X_val.to(self.device, non_blocking=True), y_val.to(self.device, non_blocking=True)

                val_pred = self.model(X_val)

                # Calculate loss and accuracy (per batch)
                val_loss += self.loss_fn(val_pred, y_val).item()
                self.accuracy_fn.update(val_pred, y_val)

            # Adjust metrics and print out
            val_loss /= len(data_loader)
            val_acc = self.accuracy_fn.compute().item()
            self.accuracy_fn.reset()

            logger.debug(
                f"Validation loss: {val_loss:.5f} | Validation accuracy: {val_acc:.2%}"
            )

            return val_loss

    def run(
        self,
        epochs: int,
        train_loader: torch.utils.data.DataLoader[Any],
        val_loader: DataLoader[Any],
    ) -> None:
        """Executes the full training sequence."""
        logger.debug("------------ TRAINING LOOP ------------")

        best_val_loss = float("inf")

        for epoch in tqdm(range(epochs), desc="Running Training Loop..."):
            logger.debug(f"Epoch: {epoch}")
            train_loss = self.train_step(train_loader)
            val_loss = self.validation_step(val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.learning_rates.append(current_lr)

            # --- EARLY STOPPING CHECK ---
            # Save the model exactly when it hits a new peak performance
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.model_save_path)
                logger.debug(f"Saved new best model: {self.model_save_path}")

        logger.info("Training Complete!")
