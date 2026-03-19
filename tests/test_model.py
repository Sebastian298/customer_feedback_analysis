"""Tests for the LSTM model architecture and basic operations."""

import torch

from src.model.rnn_model import SentimentLSTM


class TestSentimentLSTM:
    """Tests for the ``SentimentLSTM`` model."""

    def _make_model(self, vocab_size: int = 100) -> SentimentLSTM:
        """Create a small model instance for testing.

        Args:
            vocab_size: Vocabulary size for the embedding layer.

        Returns:
            A SentimentLSTM instance with small dimensions.
        """
        return SentimentLSTM(
            vocab_size=vocab_size,
            embedding_dim=16,
            hidden_dim=32,
            num_layers=1,
            dropout=0.0,
        )

    def test_output_shape_single_sample(self) -> None:
        """Verify output shape for a single-sample batch."""
        model = self._make_model()
        x = torch.randint(0, 100, (1, 10))
        output = model(x)
        assert output.shape == (1, 1)

    def test_output_shape_batch(self) -> None:
        """Verify output shape for a multi-sample batch."""
        model = self._make_model()
        x = torch.randint(0, 100, (8, 20))
        output = model(x)
        assert output.shape == (8, 1)

    def test_output_range(self) -> None:
        """Verify sigmoid output is between 0 and 1."""
        model = self._make_model()
        x = torch.randint(0, 100, (4, 15))
        output = model(x)
        assert (output >= 0).all()
        assert (output <= 1).all()

    def test_different_vocab_sizes(self) -> None:
        """Verify model works with different vocabulary sizes."""
        for vocab_size in [50, 500, 5000]:
            model = self._make_model(vocab_size=vocab_size)
            x = torch.randint(0, vocab_size, (2, 10))
            output = model(x)
            assert output.shape == (2, 1)

    def test_save_and_load(self, tmp_path: object) -> None:
        """Verify model can be saved and loaded correctly."""
        model = self._make_model()
        path = tmp_path / "test_model.pt"
        torch.save(model.state_dict(), path)

        loaded_model = self._make_model()
        loaded_model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True),
        )

        x = torch.randint(0, 100, (1, 10))
        with torch.no_grad():
            original_output = model(x)
            loaded_output = loaded_model(x)
        assert torch.allclose(original_output, loaded_output)
