
import streamlit as st
import pandas as pd
import joblib
import os

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AutoScope | UK Used Car Analytics",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------
# CUSTOM CSS DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* ---------- GLOBAL APP ---------- */

.stApp {
    background: linear-gradient(135deg, #071525 0%, #0B1D32 55%, #102943 100%);
    color: #EAF2FA;
    font-family: 'Segoe UI', sans-serif;
}

/* Remove white top header bar */

[data-testid="stHeader"] {
    background: transparent !important;
}

[data-testid="stToolbar"] {
    right: 1rem;
}

[data-testid="stAppViewContainer"] {
    background: transparent;
}

[data-testid="stMain"] {
    background: transparent;
}

/* Main content spacing */

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 2rem;
    max-width: 1250px;
}

/* ---------- FONT STYLING ---------- */

h1 {
    color: #FFFFFF !important;
    font-size: 2.7rem !important;
    font-weight: 750 !important;
}

h2 {
    color: #DCEBFA !important;
    font-size: 1.9rem !important;
    font-weight: 650 !important;
}

h3 {
    color: #55B8FF !important;
    font-size: 1.35rem !important;
}

p, li, label, .stMarkdown {
    color: #D4E2F0;
    font-size: 1rem;
    line-height: 1.65;
}

/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #071321 0%, #0D2540 100%);
    border-right: 1px solid #244565;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.5rem;
}

/* Sidebar branding */

.sidebar-brand {
    text-align: center;
    padding: 15px 5px 22px 5px;
}

.sidebar-brand h1 {
    color: #36AFFF !important;
    font-size: 2.15rem !important;
    margin-bottom: 3px;
    letter-spacing: 1px;
}

.sidebar-brand p {
    color: #9DBBD7 !important;
    font-size: 0.85rem !important;
    margin-top: 0;
}

/* Sidebar divider */

.sidebar-divider {
    border: none;
    border-top: 1px solid #294967;
    margin: 10px 0 25px 0;
}

/* Navigation buttons */

[data-testid="stSidebar"] div.stButton {
    width: 100%;
}

[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    min-height: 58px;
    display: flex;
    justify-content: center;
    align-items: center;
    text-align: center;

    background: #142D48;
    color: #EAF4FF !important;

    border: 1px solid #315475;
    border-radius: 12px;

    font-size: 1.12rem !important;
    font-weight: 650 !important;

    margin: 10px 0;
    padding: 12px 8px;

    transition: all 0.25s ease;
}

/* Button hover */

[data-testid="stSidebar"] div.stButton > button:hover {
    background: #0878C9;
    border-color: #43B7FF;
    color: #FFFFFF !important;
    transform: translateY(-2px);
}

/* Button focus */

[data-testid="stSidebar"] div.stButton > button:focus {
    box-shadow: 0 0 0 2px #36AFFF;
    border-color: #36AFFF;
}

/* ---------- METRIC CARDS ---------- */

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142D48, #1A3A5B);
    border: 1px solid #315779;
    border-radius: 15px;
    padding: 22px 20px;
}

[data-testid="stMetricLabel"] {
    color: #AFCBE5 !important;
    font-size: 1rem !important;
}

[data-testid="stMetricValue"] {
    color: #4AB8FF !important;
    font-size: 2rem !important;
    font-weight: 750 !important;
}

/* ---------- INPUTS ---------- */

.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #142D48 !important;
    color: #FFFFFF !important;
    border-radius: 8px;
}

.stSelectbox label,
.stNumberInput label {
    color: #DCEBFA !important;
    font-weight: 600;
}

/* ---------- ALERTS ---------- */

.stAlert {
    border-radius: 12px;
}

/* ---------- HORIZONTAL DIVIDER ---------- */

hr {
    border-color: #31506D !important;
}

/* ---------- FOOTER ---------- */

.footer {
    text-align: center;
    color: #8DAAC5;
    font-size: 0.85rem;
    padding: 25px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_models():

    rf_model = joblib.load(
        os.path.join(BASE_DIR, "random_forest_model.pkl")
    )

    preprocessor = joblib.load(
        os.path.join(BASE_DIR, "preprocessor.pkl")
    )

    kmeans_model = joblib.load(
        os.path.join(BASE_DIR, "kmeans_model.pkl")
    )

    clustering_preprocessor = joblib.load(
        os.path.join(BASE_DIR, "clustering_preprocessor.pkl")
    )

    pca_model = joblib.load(
        os.path.join(BASE_DIR, "pca_33_model.pkl")
    )

    return (
        rf_model,
        preprocessor,
        kmeans_model,
        clustering_preprocessor,
        pca_model
    )


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():

    return pd.read_csv(
        os.path.join(BASE_DIR, "autoscope_kmeans_clustered.csv")
    )


# --------------------------------------------------
# SIDEBAR BRANDING
# --------------------------------------------------

st.sidebar.markdown("""
<div class="sidebar-brand">
    <h1>AutoScope</h1>
    <p>UK USED CAR MARKET ANALYTICS</p>
</div>

<hr class="sidebar-divider">
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

if "page" not in st.session_state:
    st.session_state.page = "Home"

if st.sidebar.button("HOME", key="nav_home"):
    st.session_state.page = "Home"

if st.sidebar.button("PRICE PREDICTION", key="nav_price"):
    st.session_state.page = "Price Prediction"

if st.sidebar.button("MARKET SEGMENTATION", key="nav_market"):
    st.session_state.page = "Market Segmentation"

page = st.session_state.page


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("🚗 AutoScope")

st.markdown(
    "<p style='color:#8FCFFF; font-size:1.15rem; "
    "font-weight:500;'>Mapping the UK Used Car Market "
    "using Machine Learning</p>",
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.header("Welcome to AutoScope")

    st.markdown(
        "Discover insights into the UK used car market "
        "through Machine Learning and Data Analytics."
    )

    try:

        data = load_data()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="TOTAL CARS",
                value=f"{len(data):,}"
            )

        with col2:
            st.metric(
                label="CAR BRANDS",
                value=f"{data['brand'].nunique():,}"
            )

        with col3:
            st.metric(
                label="CAR MODELS",
                value=f"{data['model'].nunique():,}"
            )

        st.divider()

        st.header("Project Overview")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### 💷 Price Prediction")

            st.write(
                "Estimate used car market prices using "
                "a trained Random Forest Regression model."
            )

            st.markdown("### 📊 Market Segmentation")

            st.write(
                "Identify different used car market segments "
                "using K-Means clustering."
            )

        with col2:

            st.markdown("### 🔍 Dimensionality Reduction")

            st.write(
                "Explore complex automotive data using "
                "PCA and t-SNE techniques."
            )

            st.markdown("### 📈 Business Insights")

            st.write(
                "Understand vehicle characteristics and "
                "discover meaningful market patterns."
            )

    except Exception as e:

        st.error(f"Dataset loading error: {e}")


# --------------------------------------------------
# PRICE PREDICTION PAGE
# --------------------------------------------------

elif page == "Price Prediction":

    st.header("Car Price Prediction")

    st.info(
        "Enter vehicle details to estimate its UK market price."
    )

    st.warning(
        "Price prediction interface is being prepared."
    )


# --------------------------------------------------
# MARKET SEGMENTATION PAGE
# --------------------------------------------------

elif page == "Market Segmentation":

    st.header("Car Market Segmentation")

    st.info(
        "Explore vehicle segments identified using K-Means clustering."
    )

    st.warning(
        "Market segmentation interface is being prepared."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    AutoScope | UK Used Car Market Analytics
    <br>
    Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
