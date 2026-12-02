import html
import time
import textwrap
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# 1. PAGE CONFIGURATION AND FILE PATHS
# ============================================================

st.set_page_config(
    page_title="Samsung | Sentiment AI",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_svm_model.pkl"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.pkl"

# Confirm these numeric labels match the labels used during training.
NUMERIC_LABEL_MAP = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}


# ============================================================
# 2. HTML RENDERING HELPER
# ============================================================

def render_html(content):
    """Render HTML directly so Streamlit's Markdown parser cannot show it as code."""
    st.html(textwrap.dedent(content).strip())


# ============================================================
# 3. LOAD TRAINED MODEL AND TF-IDF VECTORIZER
# ============================================================

@st.cache_resource
def load_model():
    trained_model = joblib.load(MODEL_PATH)
    trained_vectorizer = joblib.load(VECTORIZER_PATH)
    return trained_model, trained_vectorizer


try:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    if not VECTORIZER_PATH.is_file():
        raise FileNotFoundError(
            f"TF-IDF vectorizer file not found: {VECTORIZER_PATH}"
        )

    model, tfidf_vectorizer = load_model()

except Exception as exc:
    st.error(f"Unable to load the model files: {exc}")
    st.info(
        "Keep app.py, best_svm_model.pkl, and "
        "tfidf_vectorizer.pkl in the same folder."
    )
    st.stop()


# ============================================================
# 4. SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# ============================================================
# 5. CUSTOM CSS
# ============================================================

st.markdown(
    textwrap.dedent("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

    html {
        scroll-behavior: smooth;
    }

    .stApp {
        background:
            radial-gradient(circle at 10% 10%, rgba(124,58,237,.22), transparent 30%),
            radial-gradient(circle at 90% 35%, rgba(6,182,212,.18), transparent 30%),
            linear-gradient(135deg, #070b18, #10142c, #071827);
        color: #ffffff;
        font-family: 'Inter', sans-serif;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    .block-container {
        max-width: 1350px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3, h4, p, label {
        color: #f8fafc !important;
    }

    p {
        line-height: 1.7;
    }

    .hero {
        position: relative;
        overflow: hidden;
        text-align: center;
        padding: 65px 25px;
        margin-bottom: 35px;
        border-radius: 28px;
        background: linear-gradient(
            135deg,
            rgba(124,58,237,.20),
            rgba(8,145,178,.14)
        );
        border: 1px solid rgba(167,139,250,.35);
        box-shadow: 0 20px 60px rgba(0,0,0,.35);
        animation: heroGlow 5s infinite alternate;
    }

    @keyframes heroGlow {
        from { box-shadow: 0 10px 35px rgba(124,58,237,.12); }
        to { box-shadow: 0 15px 55px rgba(6,182,212,.22); }
    }

    .hero-tag {
        display: inline-block;
        padding: 10px 22px;
        margin-bottom: 22px;
        border-radius: 30px;
        color: #ddd6fe;
        background: rgba(139,92,246,.16);
        border: 1px solid rgba(196,181,253,.4);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
    }

    .hero h1 {
        font-size: clamp(32px, 5vw, 60px);
        font-weight: 900;
        letter-spacing: 1px;
        background: linear-gradient(90deg, #ffffff, #c4b5fd, #67e8f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero p {
        color: #cbd5e1 !important;
        font-size: 16px;
    }

    .section-heading {
        font-size: 23px;
        font-weight: 900;
        color: #e9d5ff;
        margin: 30px 0 20px;
    }

    .feature-card {
        min-height: 175px;
        padding: 25px 18px;
        border-radius: 20px;
        background: linear-gradient(145deg, rgba(42,48,87,.95), rgba(17,23,48,.95));
        border: 1px solid rgba(148,163,184,.25);
        box-shadow: 0 12px 30px rgba(0,0,0,.3);
        transition: all .35s ease;
    }

    .feature-card:hover {
        transform: translateY(-10px);
        border-color: #8b5cf6;
        box-shadow: 0 25px 50px rgba(124,58,237,.28);
    }

    .feature-icon {
        font-size: 36px;
        margin-bottom: 15px;
    }

    .feature-title {
        color: #ffffff;
        font-size: 15px;
        font-weight: 900;
    }

    .feature-description {
        color: #a5b4fc;
        font-size: 12px;
        margin-top: 8px;
    }

    .glass-panel {
        padding: 25px;
        height: 100%;
        border-radius: 22px;
        background: rgba(25,31,58,.78);
        border: 1px solid rgba(148,163,184,.22);
        box-shadow: 0 15px 35px rgba(0,0,0,.24);
        backdrop-filter: blur(15px);
    }

    .workflow-step {
        padding: 15px;
        margin-bottom: 13px;
        border-radius: 13px;
        background: rgba(139,92,246,.10);
        border-left: 4px solid #8b5cf6;
        transition: all .3s ease;
    }

    .workflow-step:hover {
        background: rgba(139,92,246,.22);
        transform: translateX(5px);
        border-left-color: #22d3ee;
    }

    .workflow-title {
        color: #c4b5fd;
        font-weight: 800;
        font-size: 14px;
    }

    .workflow-description {
        color: #cbd5e1;
        font-size: 12px;
        margin-top: 5px;
    }

    .stTextArea textarea {
        background: rgba(9,15,35,.96) !important;
        color: #ffffff !important;
        border: 1px solid #6254a8 !important;
        border-radius: 15px !important;
        font-size: 15px !important;
        padding: 15px !important;
    }

    .stSelectbox div[data-baseweb="select"] > div {
        background: #151b37 !important;
        border-color: #6254a8 !important;
        color: white !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        width: 100%;
        min-height: 45px;
        border: 1px solid rgba(255,255,255,.12);
        border-radius: 12px;
        color: white !important;
        background: linear-gradient(100deg, #7c3aed, #2563eb, #0891b2);
        font-weight: 800;
        transition: all .3s ease;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(99,102,241,.4);
        border-color: #67e8f9;
    }

    .result-card {
        padding: 35px;
        margin-top: 20px;
        text-align: center;
        border-radius: 24px;
        background: linear-gradient(
            135deg,
            rgba(88,64,180,.24),
            rgba(8,145,178,.16)
        );
        border: 1px solid rgba(139,92,246,.5);
        box-shadow: 0 15px 45px rgba(0,0,0,.25);
        animation: resultAppear .6s ease;
    }

    @keyframes resultAppear {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .result-emoji {
        font-size: 65px;
    }

    .result-label {
        font-size: 34px;
        font-weight: 900;
        margin-top: 12px;
    }

    .result-subtitle {
        color: #cbd5e1;
        font-size: 14px;
        margin-top: 10px;
    }

    div[data-testid="stMetric"] {
        background: rgba(35,42,76,.85);
        border: 1px solid rgba(139,92,246,.28);
        padding: 20px;
        border-radius: 17px;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(139,92,246,.3);
        border-radius: 15px;
        overflow: hidden;
    }

    hr {
        border-color: rgba(148,163,184,.2);
        margin: 40px 0;
    }

    .footer {
        text-align: center;
        padding: 35px 15px;
        margin-top: 45px;
        border-top: 1px solid rgba(148,163,184,.2);
        color: #94a3b8;
        font-size: 13px;
        line-height: 2;
    }

    @media (max-width: 768px) {
        .hero { padding: 35px 15px; }
        .feature-card { min-height: 130px; }
        .result-card { padding: 20px; }
        .section-heading { font-size: 19px; }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: .01ms !important;
            transition-duration: .01ms !important;
        }
    }
    </style>
    """),
    unsafe_allow_html=True,
)


# ============================================================
# 6. SENTIMENT ANALYSIS HELPERS
# ============================================================

def clean_label(prediction):
    """Convert the model output into a readable sentiment label."""
    value = prediction.item() if hasattr(prediction, "item") else prediction

    label_mapping = {
        "positive": "Positive",
        "pos": "Positive",
        "negative": "Negative",
        "neg": "Negative",
        "neutral": "Neutral",
        "neu": "Neutral",
    }

    normalized = str(value).strip().lower()

    if normalized in label_mapping:
        return label_mapping[normalized]

    try:
        numeric_value = int(normalized)
        return NUMERIC_LABEL_MAP.get(numeric_value, str(value).title())
    except (ValueError, TypeError):
        return str(value).title()


def analyze_sentiment(review):
    """Vectorize one review and return its predicted sentiment."""
    transformed_review = tfidf_vectorizer.transform([review])
    raw_prediction = model.predict(transformed_review)[0]
    sentiment = clean_label(raw_prediction)

    confidence = None

    # Probability is available only if the SVM was trained accordingly.
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(transformed_review)[0]
            classes = list(model.classes_)

            predicted_index = next(
                i for i, class_label in enumerate(classes)
                if class_label == raw_prediction
            )

            confidence = float(probabilities[predicted_index]) * 100

        except (ValueError, StopIteration, AttributeError, TypeError):
            confidence = None

    return sentiment, confidence


def sentiment_details(sentiment):
    details = {
        "Positive": {
            "emoji": "😊",
            "color": "#4ade80",
            "description": "The review expresses a positive customer experience.",
        },
        "Negative": {
            "emoji": "😞",
            "color": "#fb7185",
            "description": "The review expresses a negative customer experience.",
        },
        "Neutral": {
            "emoji": "😐",
            "color": "#60a5fa",
            "description": "The review expresses a neutral customer experience.",
        },
    }

    return details.get(
        sentiment,
        {
            "emoji": "🤖",
            "color": "#c4b5fd",
            "description": "Prediction completed.",
        },
    )


# ============================================================
# 7. HERO SECTION
# ============================================================

render_html("""
<div class="hero">
    <div class="hero-tag">✦ POWERED BY ARTIFICIAL INTELLIGENCE ✦</div>
    <h1>📱 SAMSUNG SENTIMENT AI</h1>
    <p>
        Discover customer emotions with intelligent
        Natural Language Processing and Machine Learning.
    </p>
    <p>
        ✨ TF-IDF &nbsp; • &nbsp;
        Support Vector Machine &nbsp; • &nbsp;
        Natural Language Processing
    </p>
</div>
""")


# ============================================================
# 8. AI MODEL OVERVIEW
# ============================================================

render_html(
    '<div class="section-heading">⚡ AI Model Overview</div>'
)

features = [
    ("🧠", "SVM MODEL", "Trained classifier"),
    ("📊", "TF-IDF", "Text vectorization"),
    ("💬", "NLP", "Review processing"),
    ("🚀", "REAL TIME", "Instant prediction"),
]

feature_columns = st.columns(4)

for column, feature in zip(feature_columns, features):
    with column:
        render_html(f"""
        <div class="feature-card">
            <div class="feature-icon">{feature[0]}</div>
            <div class="feature-title">{feature[1]}</div>
            <div class="feature-description">{feature[2]}</div>
        </div>
        """)


# ============================================================
# 9. SAMPLE REVIEWS
# ============================================================

SAMPLE_REVIEWS = {
    "Positive Review": (
        "Samsung has excellent camera quality, amazing battery life "
        "and very smooth performance. I really love this phone."
    ),
    "Negative Review": (
        "Very disappointed with this Samsung phone. The battery drains "
        "quickly and the performance is poor."
    ),
    "Neutral Review": (
        "The phone comes with 128GB storage, a 6.5 inch display "
        "and a standard camera setup."
    ),
}


# ============================================================
# 10. CUSTOMER REVIEW ANALYZER AND AI WORKFLOW
# ============================================================

render_html(
    '<div class="section-heading">✨ Customer Review Analyzer</div>'
)

left, right = st.columns([1.5, 1], gap="large")

with left:
    render_html("""
    <div class="glass-panel">
        <h3>💬 Analyze Customer Feedback</h3>
        <p style="color:#cbd5e1;font-size:14px;">
            Enter a Samsung customer review below and let our AI
            understand its sentiment.
        </p>
    </div>
    """)

    st.write("")

    sample_choice = st.selectbox(
        "Choose a sample review",
        ["Select a sample review"] + list(SAMPLE_REVIEWS.keys()),
    )

    button_col1, button_col2 = st.columns(2)

    with button_col1:
        if st.button("✨ Load Sample Review", use_container_width=True):
            if sample_choice != "Select a sample review":
                st.session_state.review_text = SAMPLE_REVIEWS[sample_choice]
                st.rerun()
            else:
                st.warning("Please select a sample review first.")

    with button_col2:
        if st.button("🧹 Clear Review", use_container_width=True):
            st.session_state.review_text = ""
            st.session_state.last_result = None
            st.rerun()

    render_html(
        '<div class="section-heading">✍️ Write your customer review</div>'
    )

    review = st.text_area(
        "Enter your Samsung review",
        key="review_text",
        height=160,
        max_chars=5000,
        placeholder=(
            "Example: Samsung phone has excellent camera quality "
            "and battery performance..."
        ),
        label_visibility="collapsed",
    )

    st.caption(f"✍️ Characters: {len(review)} / 5000")

    analyze_clicked = st.button(
        "🚀 ANALYZE CUSTOMER SENTIMENT",
        use_container_width=True,
    )

    if analyze_clicked:
        if not review.strip():
            st.warning("Please enter a customer review first.")
        else:
            with st.spinner("🤖 AI is analyzing your customer review..."):
                try:
                    prediction, confidence = analyze_sentiment(review)

                    result = {
                        "review": review,
                        "sentiment": prediction,
                        "confidence": confidence,
                    }

                    st.session_state.last_result = result

                    st.session_state.history.append(
                        {
                            "Review": review,
                            "Sentiment": prediction,
                            "Confidence": (
                                f"{confidence:.2f}%"
                                if confidence is not None
                                else "Not available"
                            ),
                            "Time": time.strftime("%d-%m-%Y %H:%M:%S"),
                        }
                    )

                except Exception as exc:
                    st.error(f"Prediction error: {exc}")

with right:
    render_html("""
    <div class="glass-panel">
        <h3>🤖 How AI Works</h3>

        <div class="workflow-step">
            <div class="workflow-title">① Customer Review</div>
            <div class="workflow-description">Customer enters feedback.</div>
        </div>

        <div class="workflow-step">
            <div class="workflow-title">② Text Preprocessing</div>
            <div class="workflow-description">Review is passed to the trained vectorizer.</div>
        </div>

        <div class="workflow-step">
            <div class="workflow-title">③ TF-IDF Vectorizer</div>
            <div class="workflow-description">Text is transformed into numerical features.</div>
        </div>

        <div class="workflow-step">
            <div class="workflow-title">④ SVM Classifier</div>
            <div class="workflow-description">The trained model predicts sentiment.</div>
        </div>

        <div class="workflow-step">
            <div class="workflow-title">⑤ Final Prediction</div>
            <div class="workflow-description">Positive, Negative, or Neutral.</div>
        </div>
    </div>
    """)


# ============================================================
# 11. PREDICTION RESULT
# ============================================================

if st.session_state.last_result is not None:
    result = st.session_state.last_result
    sentiment = result["sentiment"]
    details = sentiment_details(sentiment)
    confidence = result["confidence"]

    st.markdown("---")

    render_html(
        '<div class="section-heading">🎯 Prediction Result</div>'
    )

    confidence_html = ""

    if confidence is not None:
        confidence_html = (
            '<p style="color:#67e8f9;font-size:16px;">'
            f"Model probability: <b>{confidence:.2f}%</b>"
            "</p>"
        )

    safe_review = html.escape(result["review"]).replace("\n", "<br>")
    safe_sentiment = html.escape(sentiment)
    safe_description = html.escape(details["description"])

    render_html(f"""
    <div class="result-card">
        <div class="result-emoji">{details["emoji"]}</div>

        <div class="result-label" style="color:{details["color"]};">
            {safe_sentiment} Sentiment
        </div>

        <div class="result-subtitle">{safe_description}</div>

        {confidence_html}

        <div style="
            margin-top:25px;
            padding:20px;
            background:rgba(0,0,0,.25);
            border-radius:15px;
            text-align:left;
            color:#e2e8f0;
            font-size:14px;
            line-height:1.8;
        ">
            <b>📝 Analyzed Customer Review</b>
            <br><br>
            {safe_review}
        </div>
    </div>
    """)


# ============================================================
# 12. SENTIMENT ANALYSIS DASHBOARD
# ============================================================

st.markdown("---")

render_html(
    '<div class="section-heading">📈 Sentiment Analysis Dashboard</div>'
)

history = st.session_state.history

if history:
    sentiments = [item["Sentiment"] for item in history]
    counts = Counter(sentiments)

    positive_count = counts.get("Positive", 0)
    negative_count = counts.get("Negative", 0)
    neutral_count = counts.get("Neutral", 0)
    total_reviews = len(history)

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric("📊 Total Reviews", total_reviews)
    metric2.metric(
        "😊 Positive",
        positive_count,
        f"{positive_count / total_reviews * 100:.1f}%",
    )
    metric3.metric(
        "😞 Negative",
        negative_count,
        f"{negative_count / total_reviews * 100:.1f}%",
    )
    metric4.metric(
        "😐 Neutral",
        neutral_count,
        f"{neutral_count / total_reviews * 100:.1f}%",
    )

    st.write("")

    chart_col1, chart_col2 = st.columns(2, gap="large")

    chart_labels = ["Positive", "Negative", "Neutral"]

    with chart_col1:
        render_html("""
        <div class="glass-panel">
            <h3>📊 Sentiment Distribution</h3>
            <p style="color:#94a3b8;">
                Number of reviews in each category
            </p>
        </div>
        """)

        chart_data = pd.DataFrame(
            {
                "Number of Reviews": [
                    positive_count,
                    negative_count,
                    neutral_count,
                ]
            },
            index=chart_labels,
        )

        st.bar_chart(chart_data, use_container_width=True)

    with chart_col2:
        render_html("""
        <div class="glass-panel">
            <h3>📈 Sentiment Percentages</h3>
            <p style="color:#94a3b8;">
                Percentage of customer opinions
            </p>
        </div>
        """)

        percentage_data = pd.DataFrame(
            {
                "Percentage": [
                    positive_count / total_reviews * 100,
                    negative_count / total_reviews * 100,
                    neutral_count / total_reviews * 100,
                ]
            },
            index=chart_labels,
        )

        st.bar_chart(percentage_data, use_container_width=True)

    render_html(
        '<div class="section-heading">📝 Review Analysis History</div>'
    )

    history_df = pd.DataFrame(history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Analysis History",
        data=csv_data,
        file_name="samsung_sentiment_history.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if st.button("🗑️ Clear Analysis History", use_container_width=True):
        st.session_state.history = []
        st.session_state.last_result = None
        st.rerun()

else:
    render_html("""
    <div class="glass-panel" style="text-align:center;padding:50px 20px;">
        <div style="font-size:65px;">📊</div>
        <h3>No Analysis Yet</h3>
        <p style="color:#94a3b8;">
            Submit your first customer review to see your analytics dashboard.
        </p>
        <p style="color:#a78bfa;font-size:13px;">
            Your sentiment statistics will appear here.
        </p>
    </div>
    """)


# ============================================================
# 13. FOOTER
# ============================================================

render_html("""
<div class="footer">
    <h3 style="color:#c4b5fd;">📱 SAMSUNG SENTIMENT AI</h3>
    <p>
        Developed using Natural Language Processing,
        TF-IDF, and Support Vector Machine.
    </p>
    <p>✨ Artificial Intelligence • Machine Learning • Streamlit</p>
    <p>© 2026 | Customer Review Sentiment Analysis Project</p>
</div>
""")
