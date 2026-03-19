"""Training and evaluation utilities for the LSTM sentiment model.

Provides functions to train the model, evaluate its performance,
and persist the best checkpoint to disk.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BATCH_SIZE,
    DROPOUT,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    LEARNING_RATE,
    MODEL_PATH,
    NUM_EPOCHS,
    NUM_LAYERS,
)
from src.model.rnn_model import SentimentLSTM

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """Container for metrics collected during training.

    Attributes:
        train_losses: Loss per epoch on the training set.
        val_losses: Loss per epoch on the validation set.
        train_accuracies: Accuracy per epoch on the training set.
        val_accuracies: Accuracy per epoch on the validation set.
        best_val_accuracy: Highest validation accuracy achieved.
        total_epochs: Number of epochs completed.
    """

    train_losses: list[float] = field(default_factory=list)
    val_losses: list[float] = field(default_factory=list)
    train_accuracies: list[float] = field(default_factory=list)
    val_accuracies: list[float] = field(default_factory=list)
    best_val_accuracy: float = 0.0
    total_epochs: int = 0


def _create_data_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = True,
) -> DataLoader:
    """Create a PyTorch DataLoader from numpy arrays.

    Args:
        X: Input sequences array.
        y: Labels array.
        batch_size: Batch size for the data loader.
        shuffle: Whether to shuffle the data.

    Returns:
        Configured DataLoader instance.
    """
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.long),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _compute_accuracy(
    predictions: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """Compute binary classification accuracy.

    Args:
        predictions: Sigmoid output probabilities.
        labels: Ground truth labels.

    Returns:
        Accuracy as a float between 0 and 1.
    """
    predicted_labels = (predictions >= 0.5).float()
    correct = (predicted_labels.squeeze() == labels).sum().item()
    return correct / len(labels)


def train_model(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    vocab_size: int,
    num_epochs: int = NUM_EPOCHS,
    model_path: Optional[Path] = None,
    progress_callback: Optional[callable] = None,
) -> tuple[SentimentLSTM, TrainingMetrics]:
    """Train the LSTM sentiment model.

    Args:
        X_train: Training input sequences.
        X_val: Validation input sequences.
        y_train: Training labels.
        y_val: Validation labels.
        vocab_size: Size of the vocabulary.
        num_epochs: Number of training epochs.
        model_path: Where to save the best model. Defaults to ``MODEL_PATH``.
        progress_callback: Optional callback ``(epoch, total, metrics_dict)``
            invoked after each epoch for UI progress reporting.

    Returns:
        Tuple of (trained model, training metrics).
    """
    model_path = model_path or MODEL_PATH
    model_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on device: %s", device)

    model = SentimentLSTM(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_loader = _create_data_loader(X_train, y_train)
    val_loader = _create_data_loader(X_val, y_val, shuffle=False)

    metrics = TrainingMetrics()

    for epoch in range(num_epochs):
        # -- Training phase --
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)

            optimizer.zero_grad()
            outputs = model(batch_X).squeeze(-1)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * len(batch_y)
            predicted = (outputs >= 0.5).float()
            epoch_correct += (predicted == batch_y).sum().item()
            epoch_total += len(batch_y)

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total

        # -- Validation phase --
        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)

        metrics.train_losses.append(train_loss)
        metrics.val_losses.append(val_loss)
        metrics.train_accuracies.append(train_acc)
        metrics.val_accuracies.append(val_acc)

        # Save best model
        if val_acc > metrics.best_val_accuracy:
            metrics.best_val_accuracy = val_acc
            torch.save(model.state_dict(), model_path)
            logger.info("Best model saved (val_acc=%.4f)", val_acc)

        logger.info(
            "Epoch %d/%d - train_loss: %.4f, train_acc: %.4f, "
            "val_loss: %.4f, val_acc: %.4f",
            epoch + 1, num_epochs, train_loss, train_acc, val_loss, val_acc,
        )

        if progress_callback:
            progress_callback(epoch + 1, num_epochs, {
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            })

    metrics.total_epochs = num_epochs
    return model, metrics


def evaluate_model(
    model: SentimentLSTM,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model on a dataset.

    Args:
        model: Trained LSTM model.
        data_loader: DataLoader with evaluation data.
        criterion: Loss function.
        device: Device to evaluate on.

    Returns:
        Tuple of (average loss, accuracy).
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_X, batch_y in data_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X).squeeze(-1)
            loss = criterion(outputs, batch_y)

            total_loss += loss.item() * len(batch_y)
            predicted = (outputs >= 0.5).float()
            total_correct += (predicted == batch_y).sum().item()
            total_samples += len(batch_y)

    avg_loss = total_loss / total_samples if total_samples else 0.0
    accuracy = total_correct / total_samples if total_samples else 0.0
    return avg_loss, accuracy
