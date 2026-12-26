
import streamlit as st
import pandas as pd
import joblib
import os
import shap
import numpy as np
import matplotlib.pyplot as plt
from streamlit_option_menu import option_menu
# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="AutoScope | UK Used Car Analytics",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# ==================================================
# 2. ROYAL NAVY BLUE AND GOLD THEME
# ==================================================
def add_royal_theme():
    bg_img = (
        "https://images.unsplash.com/"
        "photo-1503376780353-7e6692767b70"
        "?q=80&w=2070&auto=format&fit=crop"
    )
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(
                    rgba(7, 12, 23, 0.91),
                    rgba(7, 12, 23, 0.94)
                ),
                url("{bg_img}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            color: #F5F5F5;
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stToolbar"] {{
            right: 1rem;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}
        /* SIDEBAR */
        section[data-testid="stSidebar"] {{
            background-color: #080E1B !important;
            border-right: 1px solid rgba(212, 175, 55, 0.4);
        }}
        section[data-testid="stSidebar"] > div {{
            background-color: #080E1B !important;
        }}
        .sidebar-title {{
            text-align: center;
            color: #D4AF37;
            font-size: 29px;
            font-weight: 800;
            letter-spacing: 2px;
            margin-bottom: 5px;
        }}
        .sidebar-subtitle {{
            text-align: center;
            color: #A0AABF;
            font-size: 12px;
            letter-spacing: 1px;
            margin-bottom: 25px;
        }}
        /* HEADINGS */
        h1, h2, h3 {{
            color: #D4AF37 !important;
            font-weight: 700 !important;
        }}
        p, label, li {{
            color: #E0E5ED;
        }}
/* ROYAL CARDS (Equal Height Grid) */
        .royal-card {{
            background: linear-gradient(
                135deg, #15365B, #102B4C
            );
            border: 1px solid #D4AF37;
            border-radius: 15px;
            padding: 22px;
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.3);
            margin-bottom: 18px;
            height: 190px;              /* 4 boxes-um ore height */
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
        }}
        .royal-card h3 {{
            margin-top: 0;
            margin-bottom: 10px;
        }}
        .royal-card p {{
            color: #D5DCE8;
            font-size: 15px;
            margin-bottom: 0;
        }}
        /* METRIC CARDS (Exact Center Aligned) */
        div[data-testid="stMetric"] {{
            background: linear-gradient(
                135deg, #15365B, #102B4C
            );
            border: 1px solid #D4AF37;
            border-radius: 14px;
            padding: 22px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
        }}
        div[data-testid="stMetricLabel"] {{
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
            color: #E5C76B !important;
        }}
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {{
            width: 100%;
            text-align: center !important;
            color: #E5C76B !important;
            font-weight: bold;
        }}
        div[data-testid="stMetricValue"] {{
            width: 100%;
            display: flex;
            justify-content: center;
            align-items: center;
            text-align: center !important;
            color: #FFFFFF !important;
            font-size: 32px !important;
            font-weight: 750 !important;
        }}
        /* INPUTS */
        .stSelectbox label,
        .stNumberInput label {{
            color: #F0DFA8 !important;
            font-weight: 600;
        }}
        /* BUTTONS */
        div.stButton > button,
        div.stFormSubmitButton > button {{
            background: linear-gradient(
                90deg, #B8860B, #D4AF37, #F1C40F
            );
            color: #0B101D !important;
            font-weight: 800;
            border: none;
            border-radius: 9px;
            min-height: 45px;
            transition: all 0.3s ease;
        }}
        div.stButton > button:hover,
        div.stFormSubmitButton > button:hover {{
            box-shadow: 0 0 15px rgba(212, 175, 55, 0.6);
            transform: scale(1.01);
        }}
        /* SUCCESS / ALERT VISIBILITY */
        div[data-testid="stAlert"] {{
            background: linear-gradient(135deg, #103A2E, #164C3D) !important;
            border: 1px solid #2ECC71 !important;
            border-radius: 10px !important;
            color: #FFFFFF !important;
        }}
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] div {{
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }}
        /* CURRENT SELECTION HIGHLIGHT BOX */
        .selection-box {{
            background: linear-gradient(
                135deg, rgba(212, 175, 55, 0.24), rgba(16, 48, 86, 0.96)
            );
            border: 2px solid #F1C40F;
            border-radius: 15px;
            padding: 22px 26px;
            margin: 14px 0 20px 0;
            box-shadow: 0 0 22px rgba(212, 175, 55, 0.30);
            text-align: center;
        }}
        .selection-label {{
            color: #E5C76B;
            font-size: 13px;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 6px;
        }}
        .selection-value {{
            color: #FFFFFF;
            font-size: 30px;
            font-weight: 800;
            margin: 0;
        }}
        hr {{
            border-color: rgba(212, 175, 55, 0.35);
        }}
        .footer {{
            text-align: center;
            color: #A0AABF;
            font-size: 13px;
            padding: 25px 0 10px 0;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )
add_royal_theme()
# ==================================================
# 3. LOAD DATA
# ==================================================
@st.cache_data
def load_data():
    file_path = os.path.join(
        BASE_DIR,
        "autoscope_kmeans_clustered.csv"
    )
    return pd.read_csv(file_path)
@st.cache_data
def load_clustering_visualization_data():
    file_path = os.path.join(
        BASE_DIR,
        "autoscope_clustering_visualization_new.csv"
    )
    return pd.read_csv(file_path)
df = load_data()
clustering_visualization_df = load_clustering_visualization_data()
# ==================================================
# 4. LOAD REGRESSION MODEL
# ==================================================
@st.cache_resource
def load_regression_assets():
    model = joblib.load(
        os.path.join(BASE_DIR, "random_forest_model.pkl")
    )
    preprocessor = joblib.load(
        os.path.join(BASE_DIR, "preprocessor.pkl")
    )
    return model, preprocessor
# ==================================================
# 5. LOAD CLUSTERING MODELS
# ==================================================
@st.cache_resource
def load_clustering_assets():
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
        kmeans_model,
        clustering_preprocessor,
        pca_model
    )
# ==================================================
# 6. LOAD DATASET
# ==================================================
try:
    data = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()
# ==================================================
# 7. SIDEBAR NAVIGATION
# ==================================================
with st.sidebar:
    st.markdown(
        "<div style='text-align:center;font-size:48px;'>🚘</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div class='sidebar-title'>AUTOSCOPE</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<div class='sidebar-subtitle'>"
        "UK USED CAR MARKET ANALYTICS"
        "</div>",
        unsafe_allow_html=True
    )
    selected = option_menu(
        menu_title=None,
        options=[
            "Home",
            "Price Prediction",
            "Market Segmentation",
            "Market Clustering"
        ],
        icons=[
            "house-fill",
            "currency-pound",
            "diagram-3-fill",
            "layers-fill"
        ],
        default_index=0,
        styles={
            "container": {
                "padding": "6px !important",
                "background-color": "#080E1B",
                "border-radius": "10px"
            },
            "icon": {
                "color": "#E5C76B",
                "font-size": "18px",
                "margin-right": "8px"
            },
            "nav-link": {
                "font-size": "15px",
                "font-weight": "650",
                "text-align": "center",
                "color": "#E8EEF7",
                "margin": "10px 0px",
                "padding": "15px 8px",
                "border-radius": "10px",
                "border": "1px solid rgba(212,175,55,0.28)",
                "background-color": "#12233F",
                "--hover-color": "#1B355E"
            },
            "nav-link-selected": {
                "background": "linear-gradient(90deg,#B8860B,#D4AF37)",
                "color": "#0A0E17",
                "font-weight": "800",
                "border": "1px solid #F1C40F",
                "box-shadow": "0 0 15px rgba(212,175,55,0.45)"
            }
        }
    )
# ==================================================
# 8. HOME PAGE
# ==================================================
if selected == "Home":
    st.markdown(
        "<div style='background:linear-gradient(135deg,#102B4C,#15365B);"
        "padding:35px;border-radius:16px;border:1px solid #D4AF37;"
        "margin-bottom:25px;'>"
        "<h1 style='color:#E5C76B;font-size:38px;'>"
        "Welcome to AutoScope</h1>"
        "<p style='color:#FFFFFF;font-size:17px;line-height:1.7;'>"
        "Explore the UK used car market through Machine Learning. "
        "Predict vehicle resale prices and discover meaningful "
        "vehicle segments using data-driven analytics."
        "</p></div>",
        unsafe_allow_html=True
    )
    st.subheader("UK Used Car Market Overview")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "TOTAL CARS",
            f"{len(data):,}"
        )
    with col2:
        st.metric(
            "CAR BRANDS",
            f"{data['brand'].nunique():,}"
        )
    with col3:
        st.metric(
            "CAR MODELS",
            f"{data['model'].nunique():,}"
        )
    st.divider()
    st.subheader("Explore AutoScope")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="royal-card">
            <h3>💷 Price Prediction</h3>
            <p>
            Estimate the market price of a used car
            using our trained Random Forest Regression model.
            </p>
        </div>
        <div class="royal-card">
            <h3>📊 Market Segmentation</h3>
            <p>
            Discover vehicle groups identified using
            K-Means clustering.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="royal-card">
            <h3>🔍 Dimensionality Reduction</h3>
            <p>
            Explore high-dimensional automotive data
            using PCA and t-SNE.
            </p>
        </div>
        <div class="royal-card">
            <h3>📈 Business Insights</h3>
            <p>
            Understand how vehicle age, mileage,
            engine size and other factors relate to the market.
            </p>
        </div>
        """, unsafe_allow_html=True)
# ==================================================
# 9. PRICE PREDICTION PAGE
# ==================================================
elif selected == "Price Prediction":
    st.title("💷 Used Car Price Prediction")
    st.write(
        "Enter the vehicle specifications to estimate "
        "its UK market price in GBP."
    )
    brands = sorted(
        data["brand"].dropna().unique().tolist()
    )
    with st.form("price_prediction_form"):
        st.subheader("Vehicle Information")
        col1, col2 = st.columns(2)
        with col1:
            brand = st.selectbox(
                "Car Brand",
                brands
            )
            brand_models = sorted(
                data.loc[
                    data["brand"] == brand,
                    "model"
                ].dropna().unique().tolist()
            )
            model_name = st.selectbox(
                "Car Model",
                brand_models
            )
            year = st.number_input(
                "Manufacturing Year",
                min_value=int(data["year"].min()),
                max_value=int(data["year"].max()),
                value=int(data["year"].median()),
                step=1
            )
            mileage = st.number_input(
                "Mileage (Miles)",
                min_value=0,
                max_value=int(data["mileage"].max()),
                value=int(data["mileage"].median()),
                step=1000
            )
            tax = st.number_input(
                "Annual Road Tax (£)",
                min_value=0,
                max_value=int(data["tax"].max()),
                value=int(data["tax"].median()),
                step=5
            )
        with col2:
            transmission_options = sorted(
                data["transmission"].dropna().unique().tolist()
            )
            transmission = st.selectbox(
                "Transmission",
                transmission_options
            )
            fuel_options = sorted(
                data["fuelType"].dropna().unique().tolist()
            )
            fuel_type = st.selectbox(
                "Fuel Type",
                fuel_options
            )
            mpg = st.number_input(
                "Fuel Economy (MPG)",
                min_value=1.0,
                max_value=float(data["mpg"].max()),
                value=float(data["mpg"].median()),
                step=1.0
            )
            engine_size = st.number_input(
                "Engine Size (Litres)",
                min_value=0.1,
                max_value=float(data["engineSize"].max()),
                value=float(data["engineSize"].median()),
                step=0.1
            )
        predict_button = st.form_submit_button(
            "Predict Market Price"
        )
    if predict_button:
        try:
            input_data = pd.DataFrame([{
                "year": year,
                "mileage": mileage,
                "tax": tax,
                "mpg": mpg,
                "engineSize": engine_size,
                "brand": brand,
                "model": model_name,
                "transmission": transmission,
                "fuelType": fuel_type
            }])
            model, preprocessor = load_regression_assets()
            transformed_data = preprocessor.transform(input_data)
            prediction = model.predict(transformed_data)[0]
            st.success(
                "Price prediction completed successfully!"
            )
            st.metric(
                "Estimated Market Price",
                f"£{prediction:,.2f}"
            )
            st.caption(
                "This is a machine learning estimate, "
                "not a guaranteed selling price."
            )
            # ==========================================
            # CLUSTER IDENTIFICATION
            # ==========================================
            kmeans_model, clustering_preprocessor, pca_model = load_clustering_assets()
            clustering_data = clustering_preprocessor.transform(input_data)
            pca_data = pca_model.transform(clustering_data)
            cluster_number = kmeans_model.predict(pca_data)[0]
            cluster_names = {
                0: "Value-Focused Segment",
                1: "Premium & Modern Segment"
            }
            cluster_name = cluster_names.get(
                cluster_number,
                "Unknown Segment"
            )
            st.markdown("---")
            st.subheader("🚘 Market Segment Identification")
            st.metric(
                "Identified Vehicle Segment",
                cluster_name
            )
            st.write(
                f"This vehicle belongs to Cluster {cluster_number}."
            )
            # ==========================================
            # SHAP PRICE CONTRIBUTION
            # ==========================================
            st.markdown("---")
            st.subheader("📊 Why This Price?")
            # Convert sparse matrix into dense array
            dense_data = transformed_data.toarray()
            # Calculate SHAP values
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(dense_data)
            # Get feature names
            feature_names = preprocessor.get_feature_names_out()
            # Convert SHAP values into a flat array
            shap_values = np.asarray(shap_values).reshape(-1)
            # Create contribution DataFrame
            shap_df = pd.DataFrame({
                "Feature": feature_names,
                "Contribution": shap_values
            })
            # Identify price impact
            shap_df["Impact"] = shap_df["Contribution"].apply(
                lambda x: "Increases Price" if x > 0 else "Decreases Price"
            )
            # Absolute contribution
            shap_df["Absolute_Impact"] = shap_df["Contribution"].abs()
            # Select Top 12 important features
            top_features = shap_df.sort_values(
                by="Absolute_Impact",
                ascending=True
            ).tail(12)
            # Assign bar colours
            bar_colors = [
                "red" if value > 0 else "blue"
                for value in top_features["Contribution"]
            ]
            # Create large horizontal chart
            fig, ax = plt.subplots(figsize=(13, 8))
            bars = ax.barh(
                top_features["Feature"],
                top_features["Contribution"],
                color=bar_colors,
                height=0.65
            )
            # Add contribution values to bars
            for bar, value in zip(bars, top_features["Contribution"]):
                ax.text(
                    value,
                    bar.get_y() + bar.get_height() / 2,
                    f" £{value:+,.2f}",
                    va="center",
                    ha="left" if value >= 0 else "right",
                    fontsize=10,
                    fontweight="bold"
                )
            # Chart formatting
            ax.axvline(x=0, color="black", linewidth=1)
            ax.set_title(
                "Top 12 Features Affecting This Car's Predicted Price",
                fontsize=15,
                fontweight="bold"
            )
            ax.set_xlabel("Impact on Predicted Price (£)", fontsize=11)
            ax.set_ylabel("Vehicle Features", fontsize=11)
            ax.grid(axis="x", linestyle="--", alpha=0.3)
            plt.tight_layout()
            # Display chart
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            # Explanation
            st.markdown("""
            **Understanding the chart:**
            - 🔴 Red bars: Features increasing the predicted price.
            - 🔵 Blue bars: Features decreasing the predicted price.
            - Longer bars: Greater impact on the predicted price.
            - Values: Estimated contribution of each feature in GBP (£).
            """)
            # Display detailed contribution table
            st.subheader("Feature Contribution Details")
            st.dataframe(
                top_features.sort_values(
                    by="Absolute_Impact",
                    ascending=False
                )[
                    ["Feature", "Contribution", "Impact"]
                ].reset_index(drop=True),
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Prediction error: {e}")
# ==================================================
# 10. MARKET SEGMENTATION PAGE
# ==================================================
elif selected == "Market Segmentation":
    st.title("📊 UK Used Car Market Segmentation")
    st.write(
        "Discover which market segment a vehicle belongs to "
        "using our trained K-Means clustering model."
    )
    st.subheader("Enter Vehicle Specifications")
    brands = sorted(
        data["brand"].dropna().unique().tolist()
    )
    with st.form("clustering_form"):
        col1, col2 = st.columns(2)
        with col1:
            brand = st.selectbox(
                "Car Brand",
                brands,
                key="cluster_brand"
            )
            brand_models = sorted(
                data.loc[
                    data["brand"] == brand,
                    "model"
                ].dropna().unique().tolist()
            )
            model_name = st.selectbox(
                "Car Model",
                brand_models,
                key="cluster_model"
            )
            year = st.number_input(
                "Manufacturing Year",
                min_value=int(data["year"].min()),
                max_value=int(data["year"].max()),
                value=int(data["year"].median()),
                key="cluster_year"
            )
            mileage = st.number_input(
                "Mileage (Miles)",
                min_value=0,
                max_value=int(data["mileage"].max()),
                value=int(data["mileage"].median()),
                step=1000,
                key="cluster_mileage"
            )
            tax = st.number_input(
                "Annual Road Tax (£)",
                min_value=0,
                max_value=int(data["tax"].max()),
                value=int(data["tax"].median()),
                key="cluster_tax"
            )
        with col2:
            transmission = st.selectbox(
                "Transmission",
                sorted(data["transmission"].dropna().unique()),
                key="cluster_transmission"
            )
            fuel_type = st.selectbox(
                "Fuel Type",
                sorted(data["fuelType"].dropna().unique()),
                key="cluster_fuel"
            )
            mpg = st.number_input(
                "Fuel Economy (MPG)",
                min_value=1.0,
                max_value=float(data["mpg"].max()),
                value=float(data["mpg"].median()),
                key="cluster_mpg"
            )
            engine_size = st.number_input(
                "Engine Size (Litres)",
                min_value=0.1,
                max_value=float(data["engineSize"].max()),
                value=float(data["engineSize"].median()),
                key="cluster_engine"
            )
        cluster_button = st.form_submit_button(
            "Identify Market Segment"
        )
    if cluster_button:
        try:
            input_data = pd.DataFrame([{
                "year": year,
                "mileage": mileage,
                "tax": tax,
                "mpg": mpg,
                "engineSize": engine_size,
                "brand": brand,
                "model": model_name,
                "transmission": transmission,
                "fuelType": fuel_type
            }])
            (
                kmeans_model,
                clustering_preprocessor,
                pca_model
            ) = load_clustering_assets()
            transformed_data = clustering_preprocessor.transform(
                input_data
            )
            pca_data = pca_model.transform(transformed_data)
            cluster = int(
                kmeans_model.predict(pca_data)[0]
            )
            st.success(
                "Vehicle segmentation completed!"
            )
            if cluster == 0:
                st.subheader(
                    "Value-Focused Segment"
                )
                st.write(
                    "This segment generally contains older vehicles "
                    "with higher mileage and lower market prices."
                )
            elif cluster == 1:
                st.subheader(
                    "Premium & Modern Segment"
                )
                st.write(
                    "This segment generally contains newer vehicles "
                    "with lower mileage and higher market prices."
                )
            cluster_data = data[
                data["KMeans_Cluster"] == cluster
            ]
            if not cluster_data.empty:
                st.subheader("Cluster Market Profile")
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric(
                        "Vehicles in Segment",
                        f"{len(cluster_data):,}"
                    )
                with c2:
                    st.metric(
                        "Average Market Price",
                        f"£{cluster_data['price'].mean():,.0f}"
                    )
                with c3:
                    st.metric(
                        "Average Mileage",
                        f"{cluster_data['mileage'].mean():,.0f} miles"
                    )
                st.write(
                    "**Popular Brands in this Segment**"
                )
                st.dataframe(
                    cluster_data["brand"]
                    .value_counts()
                    .head(5)
                    .rename_axis("Brand")
                    .reset_index(name="Vehicles"),
                    use_container_width=True,
                    hide_index=True
                )
                st.subheader("Cluster Distribution")
                cluster_counts = (
                    data["KMeans_Cluster"]
                    .value_counts()
                    .sort_index()
                )
                cluster_counts.index = cluster_counts.index.map({
                    0: "Value-Focused Segment",
                    1: "Premium & Modern Segment"
                })
                st.bar_chart(cluster_counts)
                st.write("Cluster-wise Vehicle Count:")
                st.dataframe(
                    cluster_counts.rename("Number of Cars"),
                    use_container_width=True
                )
                st.subheader("Cluster Comparison")
                cluster_comparison = (
                    data.groupby("KMeans_Cluster")
                    .agg({
                        "price": "mean",
                        "year": "mean",
                        "mileage": "mean"
                    })
                    .rename(index={
                        0: "Value",
                        1: "Premium"
                    })
                    .rename(columns={
                        "price": "Average Price (£)",
                        "year": "Average Year",
                        "mileage": "Average Mileage"
                    })
                    .round(2)
                )
                st.bar_chart(cluster_comparison)
                st.write("Cluster Comparison Details:")
                st.dataframe(
                    cluster_comparison,
                    use_container_width=True
                )
                st.subheader("Top 5 Brands by Cluster")
                for cluster_id, cluster_name in {
                    0: "Value",
                    1: "Premium"
                }.items():
                    st.write(f"**{cluster_name} Segment**")
                    top_brands = (
                        data[data["KMeans_Cluster"] == cluster_id]
                        ["brand"]
                        .value_counts()
                        .head(5)
                    )
                    st.bar_chart(top_brands)
                    st.dataframe(
                        top_brands.rename("Number of Cars"),
                        use_container_width=True
                    )
        except Exception as e:
            st.error(f"Segmentation error: {e}")
# ==================================================
# 11. MARKET CLUSTERING PAGE
# ==================================================
elif selected == "Market Clustering":
    st.title("UK Used Car Market Clustering")
    st.write(
        "Explore different clustering algorithms and "
        "dimensionality reduction techniques."
    )
    st.markdown("---")
    # ==================================================
    # CLUSTERING CONFIGURATION
    # ==================================================
    st.subheader("Clustering Configuration")
    col1, col2 = st.columns(2)
    with col1:
        clustering_algorithm = st.selectbox(
            "Select Clustering Algorithm",
            [
                "K-Means",
                "Agglomerative Clustering",
                "DBSCAN"
            ],
            key="market_clustering_algorithm"
        )
    with col2:
        visualization_method = st.selectbox(
            "Select Visualization Method",
            [
                "PCA",
                "t-SNE"
            ],
            key="market_visualization_method"
        )
    # ==================================================
    # CURRENT CLUSTERING SELECTION DISPLAY
    # ==================================================
    st.markdown(
        f"""
        <div class="selection-box">
            <div class="selection-label">CURRENT SELECTION</div>
            <p class="selection-value">{clustering_algorithm} | {visualization_method} Visualization</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    # ==================================================
    # SELECT CLUSTER LABELS
    # ==================================================
    if clustering_algorithm == "K-Means":
        cluster_column = "KMeans_Cluster"
    elif clustering_algorithm == "Agglomerative Clustering":
        cluster_column = "Agglomerative_Cluster"
    else:
        cluster_column = "DBSCAN_Cluster"
    # ==================================================
    # SELECT VISUALIZATION COORDINATES
    # ==================================================
    if visualization_method == "PCA":
        x_column = "PCA_1"
        y_column = "PCA_2"
    else:
        x_column = "TSNE_1"
        y_column = "TSNE_2"
    # ==================================================
    # PREPARE VISUALIZATION DATA
    # ==================================================
    plot_df = clustering_visualization_df[
        [x_column, y_column, cluster_column]
    ].copy()
    plot_df["Cluster"] = plot_df[
        cluster_column
    ].astype(str)
    # ==================================================
    # DISPLAY CLUSTER VISUALIZATION
    # ==================================================
    st.markdown("---")
    st.subheader(
        f"{clustering_algorithm} - {visualization_method} Visualization"
    )
    st.scatter_chart(
        plot_df,
        x=x_column,
        y=y_column,
        color="Cluster",
        size=20
    )
    # ==================================================
    # CLUSTER DISTRIBUTION
    # ==================================================
    st.subheader("Cluster Distribution")
    cluster_counts = (
        plot_df["Cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    cluster_counts.columns = [
        "Cluster",
        "Number of Cars"
    ]
    cluster_chart_data = cluster_counts.set_index(
        "Cluster"
    )
    st.bar_chart(
        cluster_chart_data["Number of Cars"],
        color="#D4AF37"
    )
    # ==================================================
    # CLUSTER PROFILE
    # ==================================================
    sample_row_indices = clustering_visualization_df[
        "Sample_Index"
    ].astype(int).values
    profile_df = df.iloc[
        sample_row_indices
    ].copy()
    profile_df["Cluster"] = clustering_visualization_df[
        cluster_column
    ].values
    cluster_profile = profile_df.groupby("Cluster").agg(
        Total_Cars=("price", "count"),
        Average_Price=("price", "mean"),
        Average_Year=("year", "mean"),
        Average_Mileage=("mileage", "mean")
    ).reset_index()
    # ==================================================
    # ASSIGN MEANINGFUL CLUSTER NAMES
    # ==================================================
    if clustering_algorithm == "K-Means":
        cluster_names = {
            0: "Value-Focused Segment",
            1: "Premium & Modern Segment"
        }
    elif clustering_algorithm == "Agglomerative Clustering":
        cluster_names = {
            0: "Premium & Modern Segment",
            1: "Value-Focused Segment"
        }
    else:
        cluster_names = {
            -1: "Noise / Unclassified Vehicles",
            0: "Premium & Modern Segment",
            1: "Budget & High-Mileage Segment",
            2: "Economy Vehicle Segment",
            3: "Mid-Range Vehicle Segment",
            4: "Balanced Value Segment",
            5: "Distinctive Vehicle Segment"
        }
    cluster_profile["Cluster"] = cluster_profile[
        "Cluster"
    ].map(cluster_names)
    # ==================================================
    # DISPLAY CLUSTER PROFILE
    # ==================================================
    st.subheader("Cluster Profile Analysis")
    st.dataframe(
        cluster_profile.round(2),
        use_container_width=True
    )
# ==================================================
# 12. FOOTER
# ==================================================
st.markdown("""
<div class="footer">
    AutoScope | UK Used Car Market Analytics
    <br>
    Machine Learning • Regression • Clustering • PCA • t-SNE
</div>
""", unsafe_allow_html=True)
