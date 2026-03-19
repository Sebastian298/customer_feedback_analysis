"""Tests for the internal test dataset generator."""

from src.data.test_dataset import FeedbackItem, get_test_feedbacks


class TestGetTestFeedbacks:
    """Tests for the ``get_test_feedbacks`` function."""

    def test_returns_non_empty_list(self) -> None:
        """Verify the function returns a populated list."""
        feedbacks = get_test_feedbacks()
        assert len(feedbacks) > 0

    def test_minimum_count(self) -> None:
        """Verify at least 15 feedbacks are generated."""
        feedbacks = get_test_feedbacks()
        assert len(feedbacks) >= 15

    def test_feedback_structure(self) -> None:
        """Verify each feedback has all required keys."""
        feedbacks = get_test_feedbacks()
        required_keys = {"id", "text", "source", "customer_name"}
        for feedback in feedbacks:
            assert required_keys.issubset(feedback.keys()), (
                f"Missing keys in feedback: {required_keys - feedback.keys()}"
            )

    def test_unique_ids(self) -> None:
        """Verify all feedback IDs are unique."""
        feedbacks = get_test_feedbacks()
        ids = [fb["id"] for fb in feedbacks]
        assert len(ids) == len(set(ids))

    def test_non_empty_fields(self) -> None:
        """Verify no feedback has empty text or customer name."""
        feedbacks = get_test_feedbacks()
        for feedback in feedbacks:
            assert feedback["text"].strip(), f"Empty text for id={feedback['id']}"
            assert feedback["customer_name"].strip(), (
                f"Empty customer_name for id={feedback['id']}"
            )

    def test_has_varied_sources(self) -> None:
        """Verify feedbacks come from multiple sources."""
        feedbacks = get_test_feedbacks()
        sources = {fb["source"] for fb in feedbacks}
        assert len(sources) >= 3, (
            f"Expected at least 3 unique sources, got {len(sources)}: {sources}"
        )
