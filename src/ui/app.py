"""Main Streamlit application for Customer Feedback Analysis.

Provides the interactive UI with:
- Sidebar: model training controls and status
- Main area: carousel of feedback cards with per-card analysis
"""

import logging
import math
import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is on sys.path so ``src.*`` imports work
# when Streamlit is launched from the project directory.
_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config import DATA_DIR, KAGGLE_DATASET, MODEL_PATH, VOCAB_PATH
from src.data.kaggle_downloader import download_dataset, validate_dataset
from src.data.preprocessor import prepare_dataset
from src.data.test_dataset import get_test_feedbacks
from src.model.predictor import SentimentPredictor
from src.model.trainer import train_model
from src.ui.components import (
    render_feedback_card,
    render_model_status,
    render_result_badge,
    render_training_metrics,
)
from src.ui.styles import get_custom_css

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CARDS_PER_PAGE = 6

# -- Page config -----------------------------------------------------------

st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="🧠",
    layout="wide",
)
st.markdown(get_custom_css(), unsafe_allow_html=True)

# -- Session state initialization ------------------------------------------


def _init_session_state() -> None:
    """Initialize all session-state keys used across the app."""
    defaults = {
        "model_trained": MODEL_PATH.exists() and VOCAB_PATH.exists(),
        "training_metrics": None,
        "predictions": {},
        "current_page": 0,
        "predictor": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


_init_session_state()

# -- Sidebar ---------------------------------------------------------------

with st.sidebar:
    st.markdown("## 🧠 Model Controls")
    render_model_status(st.session_state.model_trained)

    st.markdown("---")
    st.markdown(f"**Dataset:** `{KAGGLE_DATASET}`")
    st.caption("Vishwesh Salodkar · Kaggle")

    st.markdown("---")

    if st.button("🚀 Train Model", use_container_width=True):
        with st.status("Training in progress...", expanded=True) as status:
            # Step 1: Download
            st.write("📥 Downloading dataset from Kaggle...")
            try:
                csv_path = download_dataset()
                validate_dataset(csv_path)
            except Exception as exc:
                st.error(f"Dataset download failed: {exc}")
                st.stop()
            st.write(f"✅ Dataset ready ({csv_path.name})")

            # Step 2: Preprocess
            st.write("🔧 Preprocessing text data...")
            X_train, X_val, y_train, y_val, vocab = prepare_dataset(csv_path)
            st.write(
                f"✅ Preprocessed — Train: {len(X_train)}, Val: {len(X_val)}, "
                f"Vocab: {len(vocab)} words"
            )

            # Step 3: Train
            st.write("🏋️ Training LSTM model...")

            progress_bar = st.progress(0)
            epoch_placeholder = st.empty()

            def _on_epoch(
                epoch: int,
                total: int,
                metrics_dict: dict,
            ) -> None:
                progress_bar.progress(epoch / total)
                epoch_placeholder.write(
                    f"Epoch {epoch}/{total} — "
                    f"loss: {metrics_dict['train_loss']:.4f}, "
                    f"acc: {metrics_dict['train_acc']:.2%}, "
                    f"val_acc: {metrics_dict['val_acc']:.2%}"
                )

            _, metrics = train_model(
                X_train, X_val, y_train, y_val,
                vocab_size=len(vocab),
                progress_callback=_on_epoch,
            )

            st.session_state.model_trained = True
            st.session_state.training_metrics = metrics
            st.session_state.predictor = None
            st.session_state.predictions = {}

            status.update(label="Training complete!", state="complete")

    if st.session_state.training_metrics:
        st.markdown("### 📊 Training Results")
        render_training_metrics(st.session_state.training_metrics)

# -- Main area: header -----------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>Customer Feedback Analysis</h1>
        <p>LSTM-powered sentiment analysis — analyze customer feedback in real time</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -- Main area: feedback carousel ------------------------------------------

feedbacks = get_test_feedbacks()
total_pages = max(1, math.ceil(len(feedbacks) / CARDS_PER_PAGE))

# Pagination controls
col_prev, col_info, col_next = st.columns([1, 3, 1])
with col_prev:
    if st.button("◀ Prev", disabled=st.session_state.current_page <= 0):
        st.session_state.current_page -= 1
        st.rerun()
with col_info:
    page_num = st.session_state.current_page + 1
    st.markdown(
        f'<div class="pagination-info">Page {page_num} of {total_pages}</div>',
        unsafe_allow_html=True,
    )
with col_next:
    if st.button("Next ▶", disabled=st.session_state.current_page >= total_pages - 1):
        st.session_state.current_page += 1
        st.rerun()

# Slice feedbacks for current page
start = st.session_state.current_page * CARDS_PER_PAGE
end = start + CARDS_PER_PAGE
page_feedbacks = feedbacks[start:end]

# Render cards in a 2-column grid
cols = st.columns(2)
for idx, feedback in enumerate(page_feedbacks):
    with cols[idx % 2]:
        render_feedback_card(feedback)

        fb_id = feedback["id"]
        btn_key = f"analyze_{fb_id}"

        if st.button(
            "🔍 Analyze",
            key=btn_key,
            disabled=not st.session_state.model_trained,
            use_container_width=True,
            help=(
                "Train the model first"
                if not st.session_state.model_trained
                else f"Analyze feedback #{fb_id}"
            ),
        ):
            # Lazy-load predictor on first analysis
            if st.session_state.predictor is None:
                try:
                    st.session_state.predictor = SentimentPredictor()
                except FileNotFoundError as exc:
                    st.error(str(exc))
                    st.stop()

            with st.spinner("Analyzing..."):
                result = st.session_state.predictor.predict(feedback["text"])
                st.session_state.predictions[fb_id] = result

        # Show result if available
        if fb_id in st.session_state.predictions:
            render_result_badge(st.session_state.predictions[fb_id])
            with st.expander("Processed text"):
                st.code(
                    st.session_state.predictions[fb_id]["processed_text"],
                    language=None,
                )
