"""Centralized configuration for the Customer Feedback Analysis system.

Loads environment variables and defines constants for paths,
hyperparameters, and dataset settings used across all modules.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# -- Project paths ----------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
VOCAB_PATH: Path = MODELS_DIR / "vocab.pkl"
MODEL_PATH: Path = MODELS_DIR / "best_model.pt"

# -- Kaggle credentials -----------------------------------------------------

KAGGLE_USERNAME: str = os.getenv("KAGGLE_USERNAME", "")
KAGGLE_KEY: str = os.getenv("KAGGLE_KEY", "")
KAGGLE_DATASET: str = "vishweshsalodkar/customer-feedback-dataset"
KAGGLE_FILENAME: str = "customer_feedback.csv"

# -- Preprocessing -----------------------------------------------------------

MAX_VOCAB_SIZE: int = 2_000
MAX_SEQUENCE_LENGTH: int = 64
TEST_SPLIT_RATIO: float = 0.2

# -- LSTM hyperparameters ---------------------------------------------------

EMBEDDING_DIM: int = 64
HIDDEN_DIM: int = 128
NUM_LAYERS: int = 2
DROPOUT: float = 0.3
LEARNING_RATE: float = 1e-3
BATCH_SIZE: int = 16
NUM_EPOCHS: int = 50
