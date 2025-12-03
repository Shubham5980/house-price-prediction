import pickle
import numpy as np
import streamlit as st

# ----------------------------
# Load trained model (GridSearchCV)
# ----------------------------
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model

model = load_model()

# Feature order (must match training)
FEATURE_NAMES = [
    'number of bedrooms',
    'number of bathrooms',
    'living area',
    'condition of the house',
    'Number of schools nearby',
    'Distance from the airport'
]

# ----------------------------
# Streamlit page config
# ----------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="centered"
)

# ----------------------------
# Custom CSS for beautiful UI
# ----------------------------
st.markdown("""
    <style>
    .main {
        background: radial-gradient(circle at top left, #e3f2fd 0, #f9f9ff 40%, #ffffff 100%);
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .stApp {
        background: transparent;
    }
    .title-container {
        background: white;
        padding: 1.5rem 2rem;
        border-radius: 1.5rem;
        box-shadow: 0 16px 40px rgba(15, 23, 42, 0.08);
        margin-bottom: 1.5rem;
        border: 1px solid #e0e7ff;
    }
    .title-text {
        font-size: 2.1rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.35rem;
        letter-spacing: -0.03em;
    }
    .subtitle-text {
        font-size: 0.96rem;
        color: #6b7280;
    }
    .highlight-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.8rem;
        border-radius: 999px;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 0.75rem;
        margin-top: 0.65rem;
        font-weight: 500;
    }

    .card {
        background: white;
        padding: 1.5rem;
        border-radius: 1.25rem;
        box-shadow: 0 14px 30px rgba(15, 23, 42, 0.05);
        border: 1px solid #e0e7ff;
    }

    .predict-button button {
        width: 100%;
        border-radius: 999px !important;
        font-weight: 600 !important;
        padding: 0.7rem 0 !important;
        font-size: 1rem !important;
    }

    .result-card {
        margin-top: 1.5rem;
        padding: 1.5rem;
        border-radius: 1.25rem;
        background: linear-gradient(135deg, #1d4ed8, #1e3a8a);
        color: white;
        text-align: center;
        box-shadow: 0 18px 45px rgba(30, 64, 175, 0.65);
        position: relative;
        overflow: hidden;
    }
    .result-card::before {
        content: "";
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at top left, rgba(248, 250, 252, 0.28), transparent 55%);
        opacity: 0.9;
        pointer-events: none;
    }
    .result-inner {
        position: relative;
        z-index: 1;
    }
    .result-label {
        font-size: 0.95rem;
        opacity: 0.9;
        margin-bottom: 0.35rem;
    }
    .result-value {
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        margin-bottom: 0.25rem;
    }
    .result-sub {
        font-size: 0.85rem;
        margin-top: 0.25rem;
        opacity: 0.92;
    }
    .mini-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.25);
        font-size: 0.72rem;
        margin-top: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("### ℹ️ About this app")
    st.write(
        "This app uses a trained machine learning model "
        "to estimate **house prices** based on a few key property features."
    )
    st.markdown("---")
    st.markdown("**Model info**")
    st.write(f"- Loaded object: `{type(model).__name__}`")
    if hasattr(model, "best_estimator_"):
        st.write("- Uses the best estimator from GridSearchCV")
    st.markdown("---")
    st.caption("Tip: Adjust the sliders and inputs and click **Predict** to see the price change.")

# ----------------------------
# Header
# ----------------------------
with st.container():
    st.markdown("""
        <div class="title-container">
            <div class="title-text">🏡 House Price Prediction</div>
            <div class="subtitle-text">
                Enter your house details below and get an instant price estimate powered by your ML model.
            </div>
            <div class="highlight-pill">
                <span>✅ Live ML model</span>
                <span style="opacity:0.6;">model.pkl</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

# ----------------------------
# Input form
# ----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.slider(
        "Number of bedrooms",
        min_value=1,
        max_value=10,
        value=3,
        help="Total number of bedrooms in the house."
    )

    bathrooms = st.slider(
        "Number of bathrooms",
        min_value=1,
        max_value=8,
        value=2,
        help="Total number of bathrooms in the house."
    )

    living_area = st.number_input(
        "Living area (sq ft)",
        min_value=200.0,
        max_value=10000.0,
        value=1200.0,
        step=50.0,
        help="Total interior living space of the house."
    )

with col2:
    condition = st.select_slider(
        "Condition of the house",
        options=[1, 2, 3, 4, 5],
        value=3,
        help="1 = Very Poor, 5 = Excellent (match this with your training data)."
    )

    schools_nearby = st.slider(
        "Number of schools nearby",
        min_value=0,
        max_value=20,
        value=3,
        help="Number of schools nearby (within a chosen radius)."
    )

    distance_airport = st.number_input(
        "Distance from the airport (km)",
        min_value=0.0,
        max_value=100.0,
        value=15.0,
        step=0.5,
        help="Approximate distance to the nearest airport."
    )

st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ----------------------------
# Prediction section
# ----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("#### 🔮 Get Price Prediction")

# Arrange features in the same order as training
input_features = np.array([[
    bedrooms,
    bathrooms,
    living_area,
    condition,
    schools_nearby,
    distance_airport
]])

st.markdown('<div class="predict-button">', unsafe_allow_html=True)
clicked = st.button("Predict House Price")
st.markdown('</div>', unsafe_allow_html=True)

if clicked:
    try:
        # GridSearchCV supports .predict() directly
        raw_pred = model.predict(input_features)[0]
        predicted_price = float(raw_pred)

        # Change "₹" to "$" or your currency if needed
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-inner">
                    <div class="result-label">Estimated house price</div>
                    <div class="result-value">
                        ₹ {predicted_price:,.0f}
                    </div>
                    <div class="result-sub">
                        This value is generated by your trained regression model
                        using the selected property features.
                    </div>
                    <div class="mini-chip">
                        <span>📊 Features used:</span>
                        <span>Bedrooms, Bathrooms, Living area, Condition, Schools nearby, Distance from airport</span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    except Exception as e:
        st.error(f"Something went wrong during prediction: {e}")

st.markdown("</div>", unsafe_allow_html=True)
