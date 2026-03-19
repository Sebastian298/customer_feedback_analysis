"""Inference module for sentiment prediction.

Loads a trained LSTM model and vocabulary from disk and
provides a single-text prediction interface.
"""

import logging
from pathlib import Path
from typing import Optional, TypedDict

import torch

from src.config import (
    EMBEDDING_DIM,
    HIDDEN_DIM,
    NUM_LAYERS,
    DROPOUT,
    MODEL_PATH,
)
from src.data.preprocessor import (
    clean_text,
    load_vocabulary,
    pad_sequence,
    text_to_sequence,
)
from src.model.rnn_model import SentimentLSTM

logger = logging.getLogger(__name__)


class PredictionResult(TypedDict):
    """Structure returned by ``predict_sentiment``."""

    sentiment: str
    confidence: float
    processed_text: str


class SentimentPredictor:
    """Loads a trained model and performs sentiment inference.

    Args:
        model_path: Path to the saved model state dict.
        vocab_path: Path to the persisted vocabulary pickle.
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        vocab_path: Optional[Path] = None,
    ) -> None:
        """Initialize the predictor by loading model and vocabulary."""
        self._model_path = model_path or MODEL_PATH
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._vocab = load_vocabulary(vocab_path)
        vocab_size = len(self._vocab)

        self._model = SentimentLSTM(
            vocab_size=vocab_size,
            embedding_dim=EMBEDDING_DIM,
            hidden_dim=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT,
        )

        if not self._model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self._model_path}. "
                "Please train the model first."
            )

        self._model.load_state_dict(
            torch.load(self._model_path, map_location=self._device, weights_only=True),
        )
        self._model.to(self._device)
        self._model.eval()

        logger.info("Predictor ready (device=%s).", self._device)

    def predict(self, text: str) -> PredictionResult:
        """Predict sentiment for a single input text.

        Args:
            text: Raw customer feedback text.

        Returns:
            Dictionary with sentiment label, confidence score,
            and the preprocessed text.
        """
        cleaned = clean_text(text)
        sequence = text_to_sequence(cleaned, self._vocab)
        padded = pad_sequence(sequence)

        tensor = torch.tensor([padded], dtype=torch.long).to(self._device)

        with torch.no_grad():
            output = self._model(tensor).item()

        sentiment = "Positive" if output >= 0.5 else "Negative"
        confidence = output if output >= 0.5 else 1.0 - output

        return PredictionResult(
            sentiment=sentiment,
            confidence=round(confidence, 4),
            processed_text=cleaned,
        )
