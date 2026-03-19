"""LSTM model with attention for binary sentiment classification.

Defines the ``SentimentLSTM`` neural network architecture that combines
LSTM hidden states with self-attention and mean-pooled embeddings
for robust classification even on small datasets.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SentimentLSTM(nn.Module):
    """LSTM-based model with attention for sentiment analysis.

    Combines three signal paths for robust classification:
        1. LSTM last hidden state (sequential patterns)
        2. Attention-weighted LSTM outputs (key token focus)
        3. Mean-pooled embeddings (bag-of-words baseline)

    The concatenated features go through a fully connected head
    for binary classification.

    Args:
        vocab_size: Size of the vocabulary (including special tokens).
        embedding_dim: Dimensionality of word embeddings.
        hidden_dim: Number of features in the LSTM hidden state.
        num_layers: Number of stacked LSTM layers.
        dropout: Dropout probability for regularization.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> None:
        """Initialize the LSTM model layers."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )

        # Attention layer over LSTM outputs
        self.attention = nn.Linear(hidden_dim * 2, 1)

        self.dropout = nn.Dropout(dropout)

        # Concatenate: attention-pooled (hidden*2) + last hidden (hidden*2) + mean embed
        fc_input_dim = hidden_dim * 2 + hidden_dim * 2 + embedding_dim
        self.fc1 = nn.Linear(fc_input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass through the network.

        Args:
            x: Input tensor of shape ``(batch_size, sequence_length)``
               containing token indices.

        Returns:
            Output tensor of shape ``(batch_size, 1)`` with
            sentiment probabilities.
        """
        # Create mask for non-padding positions
        mask = (x != 0).float()

        embedded = self.embedding(x)

        # Mean-pooled embeddings (bag-of-words style)
        mask_expanded = mask.unsqueeze(-1)
        sum_embedded = (embedded * mask_expanded).sum(dim=1)
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean_embedded = sum_embedded / lengths

        # Bidirectional LSTM
        lstm_out, (hidden, _) = self.lstm(embedded)

        # Last hidden state from both directions
        # hidden shape: (num_layers * 2, batch, hidden_dim)
        last_hidden = torch.cat([hidden[-2], hidden[-1]], dim=1)

        # Attention over LSTM outputs
        attn_scores = self.attention(lstm_out).squeeze(-1)
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(attn_scores, dim=1)
        attn_pooled = torch.bmm(attn_weights.unsqueeze(1), lstm_out).squeeze(1)

        # Concatenate all signal paths
        combined = torch.cat([last_hidden, attn_pooled, mean_embedded], dim=1)
        combined = self.dropout(combined)

        out = F.relu(self.fc1(combined))
        out = torch.sigmoid(self.fc2(out))
        return out
