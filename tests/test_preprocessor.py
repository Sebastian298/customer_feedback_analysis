"""Tests for the text preprocessing pipeline."""

import numpy as np

from src.data.preprocessor import (
    build_vocabulary,
    clean_text,
    encode_sentiment,
    pad_sequence,
    text_to_sequence,
    tokenize,
    PAD_IDX,
    UNK_IDX,
)


class TestCleanText:
    """Tests for the ``clean_text`` function."""

    def test_lowercases_text(self) -> None:
        """Verify that text is converted to lowercase."""
        assert clean_text("Hello WORLD") == "hello world"

    def test_removes_urls(self) -> None:
        """Verify that URLs are stripped from the text."""
        result = clean_text("Visit https://example.com for info")
        assert "https" not in result
        assert "example" not in result

    def test_removes_special_characters(self) -> None:
        """Verify that special characters are removed."""
        result = clean_text("Great product!!! 5/5 stars @company")
        assert "!" not in result
        assert "@" not in result
        assert "/" not in result

    def test_normalizes_whitespace(self) -> None:
        """Verify that extra whitespace is collapsed."""
        result = clean_text("too   many    spaces")
        assert result == "too many spaces"

    def test_empty_string(self) -> None:
        """Verify clean_text handles empty strings gracefully."""
        assert clean_text("") == ""

    def test_removes_html_tags(self) -> None:
        """Verify that HTML tags are stripped."""
        result = clean_text("This is <b>bold</b> text")
        assert "<b>" not in result
        assert "</b>" not in result


class TestTokenize:
    """Tests for the ``tokenize`` function."""

    def test_splits_on_whitespace(self) -> None:
        """Verify basic whitespace tokenization."""
        assert tokenize("hello world") == ["hello", "world"]

    def test_empty_string(self) -> None:
        """Verify empty string returns empty list."""
        assert tokenize("") == []


class TestBuildVocabulary:
    """Tests for the ``build_vocabulary`` function."""

    def test_includes_special_tokens(self) -> None:
        """Verify PAD and UNK tokens are at indices 0 and 1."""
        vocab = build_vocabulary(["hello world"])
        assert vocab["<PAD>"] == 0
        assert vocab["<UNK>"] == 1

    def test_respects_max_size(self) -> None:
        """Verify vocabulary does not exceed max_size."""
        texts = ["word1 word2 word3 word4 word5"]
        vocab = build_vocabulary(texts, max_size=4)
        assert len(vocab) <= 4

    def test_maps_words_to_indices(self) -> None:
        """Verify all words from input appear in the vocabulary."""
        texts = ["hello world"]
        vocab = build_vocabulary(texts, max_size=100)
        assert "hello" in vocab
        assert "world" in vocab


class TestTextToSequence:
    """Tests for the ``text_to_sequence`` function."""

    def test_known_words(self) -> None:
        """Verify known words are mapped to their indices."""
        vocab = {"<PAD>": 0, "<UNK>": 1, "hello": 2, "world": 3}
        result = text_to_sequence("hello world", vocab)
        assert result == [2, 3]

    def test_unknown_words(self) -> None:
        """Verify unknown words map to UNK_IDX."""
        vocab = {"<PAD>": 0, "<UNK>": 1, "hello": 2}
        result = text_to_sequence("hello stranger", vocab)
        assert result == [2, UNK_IDX]


class TestPadSequence:
    """Tests for the ``pad_sequence`` function."""

    def test_pads_short_sequence(self) -> None:
        """Verify short sequences are padded with PAD_IDX."""
        result = pad_sequence([1, 2, 3], max_length=5)
        assert result == [1, 2, 3, PAD_IDX, PAD_IDX]
        assert len(result) == 5

    def test_truncates_long_sequence(self) -> None:
        """Verify long sequences are truncated to max_length."""
        result = pad_sequence([1, 2, 3, 4, 5], max_length=3)
        assert result == [1, 2, 3]
        assert len(result) == 3

    def test_exact_length(self) -> None:
        """Verify sequences of exact length are returned as-is."""
        result = pad_sequence([1, 2, 3], max_length=3)
        assert result == [1, 2, 3]


class TestEncodeSentiment:
    """Tests for the ``encode_sentiment`` function."""

    def test_positive(self) -> None:
        """Verify 'Positive' maps to 1."""
        assert encode_sentiment("Positive") == 1

    def test_negative(self) -> None:
        """Verify 'Negative' maps to 0."""
        assert encode_sentiment("Negative") == 0

    def test_case_insensitive(self) -> None:
        """Verify encoding is case-insensitive."""
        assert encode_sentiment("positive") == 1
        assert encode_sentiment("POSITIVE") == 1

    def test_whitespace_handling(self) -> None:
        """Verify leading/trailing whitespace is handled."""
        assert encode_sentiment(" Positive ") == 1
