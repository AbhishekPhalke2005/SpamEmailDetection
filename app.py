import streamlit as st
import pandas as pd
import altair as alt
import tempfile
import os
import time
from datetime import datetime
from src.pipeline.prediction_pipeline import PredictionPipeline

# =============================================================================
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Spam Shield | Email Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# GLOBAL STYLE
# =============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }

    :root{
        --bg: #0b0f19;
        --panel: #121826;
        --panel-2: #161e2e;
        --border: #232c3d;
        --accent: #6366f1;
        --accent-2: #22d3ee;
        --spam: #f43f5e;
        --ham: #22c55e;
        --text: #e5e7eb;
        --muted: #8b94a7;
    }

    .stApp { background: radial-gradient(1200px 600px at 10% -10%, #171f33 0%, var(--bg) 55%); }

    section[data-testid="stSidebar"] {
        background: var(--panel);
        border-right: 1px solid var(--border);
    }

    h1, h2, h3, h4 { color: var(--text) !important; font-weight: 700 !important; }
    p, span, label, div { color: var(--text); }
    .muted { color: var(--muted) !important; font-size: 0.9rem; }

    /* Hero header */
    .hero {
        padding: 1.6rem 2rem;
        border-radius: 18px;
        background: linear-gradient(135deg, rgba(99,102,241,0.18), rgba(34,211,238,0.10));
        border: 1px solid var(--border);
        margin-bottom: 1.5rem;
    }
    .hero h1 { font-size: 2rem !important; margin-bottom: 0.2rem; }
    .hero p { color: var(--muted); margin: 0; }

    /* Metric cards */
    .metric-card {
        background: var(--panel);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        text-align: left;
    }
    .metric-card .label { color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; }
    .metric-card .value { font-size: 1.8rem; font-weight: 800; margin-top: 0.15rem; }

    /* Result card */
    .result-card {
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        border: 1px solid var(--border);
        margin-top: 1rem;
    }
    .result-spam { background: linear-gradient(135deg, rgba(244,63,94,0.16), rgba(244,63,94,0.04)); border-color: rgba(244,63,94,0.4); }
    .result-ham  { background: linear-gradient(135deg, rgba(34,197,94,0.16), rgba(34,197,94,0.04)); border-color: rgba(34,197,94,0.4); }
    .result-title { font-size: 1.4rem; font-weight: 800; margin-bottom: 0.2rem; }
    .badge {
        display: inline-block; padding: 0.2rem 0.7rem; border-radius: 999px;
        font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; text-transform: uppercase;
    }
    .badge-spam { background: rgba(244,63,94,0.2); color: #fda4af; }
    .badge-ham  { background: rgba(34,197,94,0.2); color: #86efac; }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, var(--accent), #4f46e5);
        color: white; border: none; border-radius: 10px;
        padding: 0.6rem 1.2rem; font-weight: 600; transition: transform 0.1s ease;
    }
    .stButton>button:hover { transform: translateY(-1px); filter: brightness(1.08); }

    .stTextArea textarea, .stTextInput input {
        background: var(--panel-2) !important; border: 1px solid var(--border) !important;
        color: var(--text) !important; border-radius: 10px !important;
    }

    div[data-testid="stFileUploader"] {
        background: var(--panel-2); border: 1px dashed var(--border); border-radius: 12px; padding: 0.8rem;
    }

    hr { border-color: var(--border) !important; }
    .footer-note { color: var(--muted); font-size: 0.78rem; text-align: center; margin-top: 2rem; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: time, snippet, prediction, confidence
if "batch_df" not in st.session_state:
    st.session_state.batch_df = None

# =============================================================================
# LOAD PIPELINE
# =============================================================================
@st.cache_resource
def get_pipeline():
    return PredictionPipeline(load_models=True)

try:
    pipeline = get_pipeline()
    model_load_error = None
except Exception as e:
    pipeline = None
    model_load_error = str(e)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🛡️ Spam Shield")
    st.caption("ML-powered email classifier")
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🏠 Overview", "✉️ Single Email", "📥 Batch (MBOX)", "🕓 History"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("#### Model Status")
    if model_load_error:
        st.error("Model failed to load")
    else:
        st.success("Model loaded & ready")

    st.markdown("---")
    total_checked = len(st.session_state.history)
    spam_flagged = len([h for h in st.session_state.history if h["prediction"] == "Spam"])
    st.markdown("#### Session Stats")
    c1, c2 = st.columns(2)
    c1.metric("Checked", total_checked)
    c2.metric("Spam", spam_flagged)

    st.markdown("---")
    st.caption("Built with Streamlit · scikit-learn")

if model_load_error:
    st.error(f"⚠️ Could not load models: {model_load_error}")
    st.stop()

# =============================================================================
# HEADER (shown on all pages)
# =============================================================================
st.markdown("""
<div class="hero">
    <h1>🛡️ Spam Shield</h1>
    <p>Detect spam in a single email or process an entire Gmail MBOX export — powered by your trained ML model.</p>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# PAGE: OVERVIEW
# =============================================================================
if page == "🏠 Overview":
    col1, col2, col3, col4 = st.columns(4)
    for col, label, value in zip(
        [col1, col2, col3, col4],
        ["Emails Checked", "Spam Detected", "Ham (Safe)", "Batches Processed"],
        [
            total_checked,
            spam_flagged,
            total_checked - spam_flagged,
            1 if st.session_state.batch_df is not None else 0,
        ],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="label">{label}</div>
            <div class="value">{value}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("###  ")
    left, right = st.columns([1.3, 1])

    with left:
        st.markdown("#### How it works")
        st.markdown("""
1. **Single Email** — paste any email text and get an instant Spam / Ham verdict with a confidence score.
2. **Batch (MBOX)** — upload a Gmail-exported `.mbox` file to classify every message at once, with a full breakdown by category.
3. **History** — every check you run this session is logged so you can review or export it later.
        """)
        st.info("Use the sidebar to jump between sections.")

    with right:
        st.markdown("#### Session Breakdown")
        if total_checked > 0:
            chart_df = pd.DataFrame({
                "Label": ["Spam", "Ham"],
                "Count": [spam_flagged, total_checked - spam_flagged],
            })
            chart = alt.Chart(chart_df).mark_arc(innerRadius=60).encode(
                theta="Count",
                color=alt.Color("Label", scale=alt.Scale(domain=["Spam", "Ham"], range=["#f43f5e", "#22c55e"])),
                tooltip=["Label", "Count"],
            ).properties(height=260)
            st.altair_chart(chart, use_container_width=True)
        else:
            st.markdown('<p class="muted">No emails checked yet this session — try the Single Email tab.</p>', unsafe_allow_html=True)

# =============================================================================
# PAGE: SINGLE EMAIL
# =============================================================================
elif page == "✉️ Single Email":
    st.markdown("### Check a Single Email")
    email_text = st.text_area(
        "Paste the email content here",
        height=220,
        placeholder="Dear friend, I have a business proposal for you...",
    )

    col_a, col_b = st.columns([1, 5])
    classify_clicked = col_a.button("🔍 Classify", type="primary")

    if classify_clicked:
        if email_text.strip():
            with st.spinner("Analyzing email..."):
                try:
                    result = pipeline.predict_single_email(email_text)
                    prediction = result["prediction"]
                    confidence = result.get("confidence", 0) or 0

                    st.session_state.history.append({
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "snippet": email_text.strip()[:80] + ("..." if len(email_text.strip()) > 80 else ""),
                        "prediction": prediction,
                        "confidence": confidence,
                    })

                    if prediction == "Spam":
                        st.markdown(f"""
                        <div class="result-card result-spam">
                            <span class="badge badge-spam">Spam Detected</span>
                            <div class="result-title">🚨 This email looks like SPAM</div>
                            <p class="muted">Confidence score: <b>{confidence:.1f}%</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="result-card result-ham">
                            <span class="badge badge-ham">Safe</span>
                            <div class="result-title">✅ This email looks like HAM (safe)</div>
                            <p class="muted">Confidence score: <b>{confidence:.1f}%</b></p>
                        </div>
                        """, unsafe_allow_html=True)

                    if confidence:
                        st.progress(min(int(confidence), 100))
                except Exception as e:
                    st.error(f"Error analyzing email: {str(e)}")
        else:
            st.warning("Please enter some text to classify.")

# =============================================================================
# PAGE: BATCH (MBOX)
# =============================================================================
elif page == "📥 Batch (MBOX)":
    st.markdown("### Process an MBOX File")
    st.markdown('<p class="muted">Upload a Gmail-exported .mbox file to classify every email inside it.</p>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload an MBOX file", type=["mbox", "txt"])

    if uploaded_file is not None:
        if st.button("⚙️ Process File", type="primary"):
            with st.spinner("Processing file... this may take a moment"):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mbox") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name

                    try:
                        df = pipeline.predict_mbox_file(tmp_path)
                        st.session_state.batch_df = df
                    finally:
                        if os.path.exists(tmp_path):
                            try:
                                os.unlink(tmp_path)
                            except Exception:
                                pass
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")

    if st.session_state.batch_df is not None:
        df = st.session_state.batch_df
        spam_count = len(df[df["Prediction"] == "Spam"])
        ham_count = len(df[df["Prediction"] == "Ham"])

        c1, c2, c3 = st.columns(3)
        for col, label, value in zip([c1, c2, c3], ["Total Emails", "Spam Found", "Ham (Safe)"], [len(df), spam_count, ham_count]):
            col.markdown(f"""
            <div class="metric-card">
                <div class="label">{label}</div>
                <div class="value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("###  ")
        chart_col, table_col = st.columns([1, 2])

        with chart_col:
            st.markdown("#### Distribution")
            chart_df = pd.DataFrame({"Label": ["Spam", "Ham"], "Count": [spam_count, ham_count]})
            chart = alt.Chart(chart_df).mark_arc(innerRadius=55).encode(
                theta="Count",
                color=alt.Color("Label", scale=alt.Scale(domain=["Spam", "Ham"], range=["#f43f5e", "#22c55e"])),
                tooltip=["Label", "Count"],
            ).properties(height=240)
            st.altair_chart(chart, use_container_width=True)

        with table_col:
            st.markdown("#### Results Preview")
            st.dataframe(df[["Time", "Subject", "Prediction"]].head(15), use_container_width=True)

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Full Results (CSV)",
            data=csv,
            file_name=f"predictions_{int(time.time())}.csv",
            mime="text/csv",
        )

# =============================================================================
# PAGE: HISTORY
# =============================================================================
elif page == "🕓 History":
    st.markdown("### Session History")
    if not st.session_state.history:
        st.markdown('<p class="muted">No emails checked yet this session.</p>', unsafe_allow_html=True)
    else:
        hist_df = pd.DataFrame(st.session_state.history).iloc[::-1].reset_index(drop=True)
        st.dataframe(hist_df, use_container_width=True)

        csv = hist_df.to_csv(index=False).encode("utf-8")
        col1, col2 = st.columns([1, 1])
        col1.download_button("⬇️ Export History (CSV)", data=csv, file_name="history.csv", mime="text/csv")
        if col2.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

# =============================================================================
# FOOTER
# =============================================================================
st.markdown('<div class="footer-note">Spam Shield · Local ML inference, nothing leaves your machine.</div>', unsafe_allow_html=True)
