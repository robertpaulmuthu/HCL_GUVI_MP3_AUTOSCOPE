
import streamlit as st
import pandas as pd
import joblib
import os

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
# 2. ROYAL NAVY BLUE + GOLD THEME
# ==================================================

def add_royal_theme():

    bg_img = (
        "https://images.unsplash.com/"
        "photo-1503376780353-7e6692767b70"
        "?q=80&w=2070&auto=format&fit=crop"
    )

    st.markdown(f"""
    <style>

    /* MAIN BACKGROUND */

    .stApp {{
        background:
            linear-gradient(
                135deg,
                rgba(7, 24, 48, 0.88),
                rgba(11, 39, 72, 0.91)
            ),
            url("{bg_img}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        color: #FFFFFF;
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
        background-color: rgba(10, 35, 65, 0.98);
        border-right: 1px solid rgba(212, 175, 55, 0.55);
    }}

    .sidebar-title {{
        text-align: center;
        color: #E5C76B;
        font-size: 29px;
        font-weight: 800;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }}

    .sidebar-subtitle {{
        text-align: center;
        color: #C1D1E5;
        font-size: 12px;
        letter-spacing: 1px;
        margin-bottom: 25px;
    }}

    /* HEADINGS */

    h1, h2, h3 {{
        color: #E5C76B !important;
        font-weight: 700 !important;
    }}

    p, label, li {{
        color: #F0F4FA;
    }}

    /* ROYAL BLUE CARDS */

    .royal-card {{
        background: linear-gradient(
            135deg,
            rgba(21, 54, 91, 0.96),
            rgba(13, 42, 75, 0.96)
        );

        border: 1px solid rgba(212, 175, 55, 0.45);
        border-radius: 15px;
        padding: 22px;
        box-shadow: 0 8px 25px rgba(0, 0, 0, 0.25);
        margin-bottom: 18px;
    }}

    .royal-card p {{
        color: #DCE7F5;
        font-size: 15px;
    }}

    /* METRICS */

    [data-testid="stMetric"] {{
        background: rgba(19, 52, 88, 0.94);
        border: 1px solid rgba(212, 175, 55, 0.50);
        border-radius: 13px;
        padding: 20px;
    }}

    [data-testid="stMetricLabel"] {{
        color: #DCE7F5 !important;
    }}

    [data-testid="stMetricValue"] {{
        color: #E5C76B !important;
        font-size: 30px !important;
        font-weight: 750 !important;
    }}

    /* INPUTS */

    .stSelectbox label,
    .stNumberInput label {{
        color: #F2DFA6 !important;
        font-weight: 600;
    }}

    .stSelectbox div[data-baseweb="select"] > div,
    .stNumberInput input {{
        background-color: #15365B !important;
        color: #FFFFFF !important;
        border-color: rgba(212, 175, 55, 0.45) !important;
    }}

    /* BUTTONS */

    div.stButton > button,
    div.stFormSubmitButton > button {{
        background: linear-gradient(
            90deg,
            #B8860B,
            #D4AF37,
            #F2D675
        );

        color: #102B4C !important;
        font-weight: 800;
        border: none;
        border-radius: 9px;
        min-height: 45px;
        transition: all 0.3s ease;
    }}

    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {{
        box-shadow: 0 0 18px rgba(212, 175, 55, 0.55);
        transform: scale(1.01);
    }}

    /* DATAFRAME */

    [data-testid="stDataFrame"] {{
        border: 1px solid rgba(212, 175, 55, 0.35);
        border-radius: 10px;
    }}

    /* DIVIDER */

    hr {{
        border-color: rgba(212, 175, 55, 0.40);
    }}

    /* FOOTER */

    .footer {{
        text-align: center;
        color: #C1D1E5;
        font-size: 13px;
        padding: 25px 0 10px 0;
    }}

    </style>
    """, unsafe_allow_html=True)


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
            "Market Segmentation"
        ],

        icons=[
            "house-fill",
            "currency-pound",
            "diagram-3-fill"
        ],

        default_index=0,

        styles={

            "container": {
                "padding": "8px",
                "background-color": "transparent"
            },

            "icon": {
                "font-size": "20px",
                "margin-right": "8px"
            },

            "nav-link": {
                "font-size": "16px",
                "font-weight": "650",
                "text-align": "center",
                "color": "#C0C6D4",
                "margin": "10px 0px",
                "padding": "15px 8px",
                "border-radius": "10px",
                "border": "1px solid rgba(255,255,255,0.10)",
                "background-color": "rgba(255,255,255,0.04)",
                "--hover-color": "rgba(212,175,55,0.20)"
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
        st.markdown(
            f"""
            <div style="
                background:linear-gradient(135deg,#15365B,#102B4C);
                border:1px solid #D4AF37;
                border-radius:14px;
                padding:22px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.25);
            ">
                <p style="
                    color:#E5C76B;
                    font-size:16px;
                    font-weight:bold;
                    margin-bottom:8px;
                ">TOTAL CARS</p>

                <h2 style="
                    color:#FFFFFF;
                    font-size:32px;
                    margin:0;
                ">{len(data):,}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background:linear-gradient(135deg,#15365B,#102B4C);
                border:1px solid #D4AF37;
                border-radius:14px;
                padding:22px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.25);
            ">
                <p style="
                    color:#E5C76B;
                    font-size:16px;
                    font-weight:bold;
                    margin-bottom:8px;
                ">CAR BRANDS</p>

                <h2 style="
                    color:#FFFFFF;
                    font-size:32px;
                    margin:0;
                ">{data['brand'].nunique():,}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div style="
                background:linear-gradient(135deg,#15365B,#102B4C);
                border:1px solid #D4AF37;
                border-radius:14px;
                padding:22px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.25);
            ">
                <p style="
                    color:#E5C76B;
                    font-size:16px;
                    font-weight:bold;
                    margin-bottom:8px;
                ">CAR MODELS</p>

                <h2 style="
                    color:#FFFFFF;
                    font-size:32px;
                    margin:0;
                ">{data['model'].nunique():,}</h2>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.subheader("Explore AutoScope")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            "<div style='background:#15365B;padding:25px;"
            "border-radius:14px;border:1px solid #D4AF37;"
            "margin-bottom:18px;'>"
            "<h3 style='color:#E5C76B;'>💷 Price Prediction</h3>"
            "<p style='color:white;'>Estimate used car resale prices "
            "using our trained Random Forest Regression model.</p>"
            "</div>"
            "<div style='background:#15365B;padding:25px;"
            "border-radius:14px;border:1px solid #D4AF37;'>"
            "<h3 style='color:#E5C76B;'>📊 Market Segmentation</h3>"
            "<p style='color:white;'>Discover vehicle groups "
            "identified using K-Means clustering.</p>"
            "</div>",
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            "<div style='background:#15365B;padding:25px;"
            "border-radius:14px;border:1px solid #D4AF37;"
            "margin-bottom:18px;'>"
            "<h3 style='color:#E5C76B;'>🔍 Dimensionality Reduction</h3>"
            "<p style='color:white;'>Explore automotive data using "
            "PCA and t-SNE techniques.</p>"
            "</div>"
            "<div style='background:#15365B;padding:25px;"
            "border-radius:14px;border:1px solid #D4AF37;'>"
            "<h3 style='color:#E5C76B;'>📈 Business Insights</h3>"
            "<p style='color:white;'>Understand how vehicle age, "
            "mileage and engine size relate to the market.</p>"
            "</div>",
            unsafe_allow_html=True
        )


# ==================================================
# 9. PRICE PREDICTION PAGE
# ==================================================

elif selected == "Price Prediction":

    st.title("💷 Used Car Price Prediction")

    st.write(
        "Enter the vehicle specifications to estimate "
        "its UK market price in GBP."
    )

    # Get actual dataset options

    brands = sorted(data["brand"].dropna().unique().tolist())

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

            st.success("Price prediction completed successfully!")

            st.metric(
                "Estimated Market Price",
                f"£{prediction:,.2f}"
            )

            st.caption(
                "This is a machine learning estimate, "
                "not a guaranteed selling price."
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

    brands = sorted(data["brand"].dropna().unique().tolist())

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

            st.success("Vehicle segmentation completed!")

            if cluster == 0:

                st.subheader("Cluster 0 – Budget / Older Vehicles")

                st.write(
                    "This segment generally contains older vehicles "
                    "with higher mileage and lower market prices."
                )

            elif cluster == 1:

                st.subheader("Cluster 1 – Newer / Higher-Value Vehicles")

                st.write(
                    "This segment generally contains newer vehicles "
                    "with lower mileage and higher market prices."
                )

            # Actual cluster statistics from dataset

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

                st.write("**Popular Brands in this Segment**")

                st.dataframe(
                    cluster_data["brand"]
                    .value_counts()
                    .head(5)
                    .rename_axis("Brand")
                    .reset_index(name="Vehicles"),
                    use_container_width=True,
                    hide_index=True
                )

        except Exception as e:

            st.error(f"Segmentation error: {e}")


# ==================================================
# 11. FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    AutoScope | UK Used Car Market Analytics
    <br>
    Machine Learning • Regression • Clustering • PCA • t-SNE
</div>
""", unsafe_allow_html=True)
