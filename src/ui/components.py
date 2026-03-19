"""Reusable UI components for the Streamlit application.

Provides functions to render feedback cards, result badges,
training metrics, and model status indicators using custom
HTML/CSS injected via ``st.markdown``.
"""

import streamlit as st

from src.data.test_dataset import FeedbackItem
from src.model.predictor import PredictionResult
from src.model.trainer import TrainingMetrics


def render_feedback_card(feedback: FeedbackItem) -> None:
    """Render a single feedback card with customer info and text.

    Args:
        feedback: Feedback item to display.
    """
    html = f"""
    <div class="feedback-card">
        <div class="card-customer">{feedback["customer_name"]}</div>
        <span class="card-source">{feedback["source"]}</span>
        <div class="card-text">{feedback["text"]}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_result_badge(result: PredictionResult) -> None:
    """Render a sentiment result with colored badge and confidence bar.

    Args:
        result: Prediction result from the LSTM model.
    """
    is_positive = result["sentiment"] == "Positive"
    badge_class = "badge-positive" if is_positive else "badge-negative"
    result_class = "result-positive" if is_positive else "result-negative"
    bar_class = "confidence-bar-positive" if is_positive else "confidence-bar-negative"
    confidence_pct = result["confidence"] * 100

    html = f"""
    <div class="result-container {result_class}">
        <span class="badge {badge_class}">{result["sentiment"]}</span>
        <div class="confidence-bar-bg">
            <div class="confidence-bar-fill {bar_class}"
                 style="width: {confidence_pct:.1f}%"></div>
        </div>
        <div class="confidence-label">
            Confidence: {confidence_pct:.1f}%
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_training_metrics(metrics: TrainingMetrics) -> None:
    """Render training results as a row of metric cards.

    Args:
        metrics: Training metrics from the completed training run.
    """
    col1, col2, col3 = st.columns(3)

    final_train_loss = metrics.train_losses[-1] if metrics.train_losses else 0
    final_val_acc = metrics.val_accuracies[-1] if metrics.val_accuracies else 0

    with col1:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{metrics.total_epochs}</div>
                <div class="metric-label">Epochs</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{final_train_loss:.4f}</div>
                <div class="metric-label">Final Loss</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-value">{final_val_acc:.1%}</div>
                <div class="metric-label">Val Accuracy</div>
            </div>""",
            unsafe_allow_html=True,
        )


def render_model_status(is_trained: bool) -> None:
    """Render the current model status indicator in the sidebar.

    Args:
        is_trained: Whether a trained model is available.
    """
    if is_trained:
        html = """
        <div class="model-status model-ready">
            &#10003; Model Trained
        </div>
        """
    else:
        html = """
        <div class="model-status model-not-ready">
            &#9888; Model Not Trained
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)
