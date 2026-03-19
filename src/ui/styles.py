"""Custom CSS styles for the Streamlit application.

Defines a cohesive dark-themed design system with card styles,
badge colors, animations, and responsive layout adjustments.
"""


def get_custom_css() -> str:
    """Return the full custom CSS block for the Streamlit app.

    Returns:
        CSS string to inject via ``st.markdown``.
    """
    return """
    <style>
    /* -- Global overrides ------------------------------------------------- */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* -- Header ----------------------------------------------------------- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem 0;
    }
    .main-header h1 {
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1rem;
        margin-top: 0;
    }

    /* -- Feedback card ---------------------------------------------------- */
    .feedback-card {
        background: linear-gradient(145deg, #1e2a3a, #1a1f36);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 16px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        transition: transform 0.25s ease, box-shadow 0.25s ease,
                    border-color 0.25s ease;
        position: relative;
        overflow: hidden;
    }
    .feedback-card::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 3px;
        background: linear-gradient(90deg, #667eea, #764ba2);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    .feedback-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(102, 126, 234, 0.15);
        border-color: rgba(102, 126, 234, 0.35);
    }
    .feedback-card:hover::before {
        opacity: 1;
    }
    .card-customer {
        color: #e2e8f0;
        font-size: 1rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .card-source {
        display: inline-block;
        background: rgba(102, 126, 234, 0.15);
        color: #667eea;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        margin-bottom: 0.7rem;
    }
    .card-text {
        color: #cbd5e0;
        font-size: 0.9rem;
        line-height: 1.55;
    }

    /* -- Result badge ----------------------------------------------------- */
    .result-container {
        margin-top: 0.8rem;
        padding: 1rem;
        border-radius: 12px;
        animation: fadeIn 0.4s ease;
    }
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }
    .result-positive {
        background: rgba(72, 187, 120, 0.1);
        border: 1px solid rgba(72, 187, 120, 0.3);
    }
    .result-negative {
        background: rgba(245, 101, 101, 0.1);
        border: 1px solid rgba(245, 101, 101, 0.3);
    }
    .badge {
        display: inline-block;
        padding: 0.25rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .badge-positive {
        background: rgba(72, 187, 120, 0.2);
        color: #48bb78;
    }
    .badge-negative {
        background: rgba(245, 101, 101, 0.2);
        color: #f56565;
    }

    /* -- Confidence bar --------------------------------------------------- */
    .confidence-bar-bg {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        height: 8px;
        margin-top: 0.5rem;
        overflow: hidden;
    }
    .confidence-bar-fill {
        height: 100%;
        border-radius: 8px;
        transition: width 0.6s ease;
    }
    .confidence-bar-positive {
        background: linear-gradient(90deg, #48bb78, #38a169);
    }
    .confidence-bar-negative {
        background: linear-gradient(90deg, #f56565, #e53e3e);
    }
    .confidence-label {
        color: #a0aec0;
        font-size: 0.8rem;
        margin-top: 0.3rem;
    }

    /* -- Sidebar model status --------------------------------------------- */
    .model-status {
        padding: 0.8rem;
        border-radius: 12px;
        text-align: center;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .model-ready {
        background: rgba(72, 187, 120, 0.1);
        border: 1px solid rgba(72, 187, 120, 0.3);
        color: #48bb78;
    }
    .model-not-ready {
        background: rgba(237, 137, 54, 0.1);
        border: 1px solid rgba(237, 137, 54, 0.3);
        color: #ed8936;
    }

    /* -- Training metrics ------------------------------------------------- */
    .metric-card {
        background: linear-gradient(145deg, #1e2a3a, #1a1f36);
        border: 1px solid rgba(102, 126, 234, 0.15);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        color: #a0aec0;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }

    /* -- Pagination ------------------------------------------------------- */
    .pagination-info {
        text-align: center;
        color: #a0aec0;
        font-size: 0.85rem;
        margin: 0.5rem 0;
    }

    /* -- Misc tweaks ------------------------------------------------------ */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.25);
    }
    </style>
    """
