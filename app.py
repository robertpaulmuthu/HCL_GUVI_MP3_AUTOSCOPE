
import streamlit as st
import pandas as pd
import joblib
import os

# Page Configuration
st.set_page_config(
    page_title="AutoScope | UK Used Car Analytics",
    page_icon="🚗",
    layout="wide"
)

# Project Folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load Models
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


# Load Dataset
@st.cache_data
def load_data():

    return pd.read_csv(
        os.path.join(BASE_DIR, "autoscope_kmeans_clustered.csv")
    )


# Application Header
st.title("🚗 AutoScope")
st.subheader("Mapping the UK Used Car Market")

st.markdown(
    "An intelligent platform for used car price prediction "
    "and market segmentation."
)

st.divider()

# Sidebar Navigation
page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Price Prediction",
        "Market Segmentation"
    ]
)

# Home Page
if page == "Home":

    st.header("Welcome to AutoScope")

    st.write(
        "Explore the UK used car market using Machine Learning."
    )

    try:
        data = load_data()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Cars", f"{len(data):,}")

        col2.metric(
            "Car Brands",
            data["brand"].nunique()
        )

        col3.metric(
            "Car Models",
            data["model"].nunique()
        )

        st.subheader("Project Overview")

        st.write(
            "- Used Car Price Prediction"
        )

        st.write(
            "- Machine Learning based Market Segmentation"
        )

        st.write(
            "- PCA and t-SNE Dimensionality Reduction"
        )

        st.write(
            "- Cluster Analysis and Business Insights"
        )

    except Exception as e:
        st.error(f"Dataset loading error: {e}")


# Price Prediction Page
elif page == "Price Prediction":

    st.header("Car Price Prediction")

    st.info(
        "Enter car details to estimate its market price."
    )

    st.warning("Price prediction interface is being prepared.")


# Market Segmentation Page
elif page == "Market Segmentation":

    st.header("Car Market Segmentation")

    st.info(
        "Explore car segments identified using K-Means clustering."
    )

    st.warning("Segmentation interface is being prepared.")
