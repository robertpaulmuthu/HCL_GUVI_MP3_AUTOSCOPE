# AutoScope: Mapping the UK Used Car Market using Clustering and Dimensionality Reduction

**AutoScope** is an interactive automotive analytics application that explores the UK used car market using Machine Learning, Regression, Clustering, and Dimensionality Reduction techniques.

The project helps users estimate used car prices, identify vehicle market segments, and explore patterns and similarities across the UK used car market.

## 🚀 Live Application

**Try AutoScope here:**

👉 https://hclguvimp3autoscope-whut7nckzt5acchdcn24kv.streamlit.app/

The application is publicly accessible. Anyone can open the link and explore its features through a web browser.

## 🎯 Project Objectives

- Analyse the UK used car market using historical vehicle data.
- Predict the estimated selling price of a used car.
- Identify different vehicle market segments using clustering.
- Explore vehicle patterns using PCA and t-SNE.
- Understand which vehicle features influence predicted prices using SHAP.
- Present the results through an interactive Streamlit dashboard.

## 📊 Dataset Overview

The project uses a combined UK used car dataset containing **105,583 vehicle records** after data cleaning.

The dataset includes the following features:

| Feature | Description |
|---|---|
| brand | Vehicle manufacturer |
| model | Vehicle model |
| year | Manufacturing year |
| price | Vehicle selling price |
| transmission | Transmission type |
| mileage | Distance travelled |
| fuelType | Fuel type |
| tax | Vehicle road tax |
| mpg | Miles per gallon |
| engineSize | Engine capacity |

## 🛠️ Project Workflow

### 1. Data Collection and Integration
- Collected used car datasets from multiple vehicle brands.
- Combined the datasets into a single dataframe.
- Standardised column names and data formats.

### 2. Data Cleaning and Preprocessing
- Removed duplicate records.
- Handled missing values.
- Identified invalid records and values.
- Checked zero and negative values.
- Prepared the dataset for further analysis.

### 3. Exploratory Data Analysis
- Analysed numerical and categorical features.
- Studied feature distributions and skewness.
- Examined correlations between vehicle features and price.
- Identified important patterns in the used car market.

### 4. Feature Engineering and Preprocessing
- Prepared numerical and categorical features.
- Applied suitable preprocessing techniques.
- Created separate preprocessing pipelines for regression and clustering.

### 5. Price Prediction – Regression
- Developed a Random Forest Regression model.
- Used vehicle specifications as input features.
- Predicted the estimated selling price of a used car.
- Evaluated model performance using R², MAE, and RMSE.

**Model Performance:**

| Metric | Result |
|---|---:|
| R² Score | 0.964 |
| MAE | £1,141.49 |
| RMSE | £1,880.28 |

### 6. Market Segmentation – K-Means Clustering
- Applied K-Means clustering to identify vehicle market segments.
- Selected K = 2 for the final segmentation.
- Compared average price, manufacturing year, mileage, and other vehicle characteristics.

The two identified segments are:

- **Value-Focused Segment** – Older vehicles with higher average mileage and lower average prices.
- **Premium & Modern Segment** – Newer vehicles with lower average mileage and higher average prices.

### 7. Dimensionality Reduction
Applied dimensionality reduction techniques to explore high-dimensional vehicle data.

**PCA (Principal Component Analysis)**
- Reduced the preprocessed feature space to 33 principal components.
- Preserved approximately 95.04% of the explained variance.

**t-SNE**
- Used a 5,000-record sample for two-dimensional visualisation.
- Helped explore similarities and patterns among vehicles.

### 8. Clustering Algorithm Comparison

The project explores three clustering algorithms:

- **K-Means:** Identifies two broad vehicle market segments.
- **Agglomerative Clustering:** Explores hierarchical group structures.
- **DBSCAN:** Identifies density-based groups and noise records.

PCA and t-SNE visualisations are used to explore the clustering results.

### 9. Model Explainability – SHAP
- Integrated SHAP to understand the contribution of vehicle features to individual price predictions.
- Identifies features that increase or decrease the predicted price.
- Displays the strongest feature contributions in the Price Prediction page.

## 💻 Streamlit Application Features

The AutoScope dashboard contains four main sections:

### Home
Provides an introduction to the project and its objectives.

### Price Prediction
- Accepts vehicle details as user inputs.
- Predicts the estimated used car price.
- Identifies the vehicle's market segment.
- Displays SHAP-based feature contributions to explain the prediction.

### Market Segmentation
- Displays the distribution of K-Means clusters.
- Compares average price, year, and mileage across segments.
- Explores the leading vehicle brands in each segment.

### Market Clustering
- Allows users to select K-Means, Agglomerative Clustering, or DBSCAN.
- Allows users to select PCA or t-SNE visualisation.
- Displays the corresponding clustering visualisations.

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- SHAP
- Streamlit
- Joblib
- Google Colab
- Git and GitHub
- Streamlit Community Cloud

## 📁 Project Structure

```text
HCL_GUVI_MP3_AUTOSCOPE/
│
├── app.py
├── requirements.txt
│
├── preprocessor.pkl
├── random_forest_model.pkl
│
├── clustering_preprocessor.pkl
├── pca_33_model.pkl
├── kmeans_model.pkl
├── agglomerative_model.pkl
│
├── autoscope_feature_engineered.csv
├── autoscope_kmeans_clustered.csv
├── autoscope_clustering_comparison.csv
├── autoscope_tsne_results.csv
├── autoscope_dbscan_tsne_results.csv
└── autoscope_clustering_visualization_new.csv
```

## ▶️ How to Use the Application

1. Open the live application using the link below.
2. Navigate to the required page from the sidebar.
3. Enter vehicle details in the Price Prediction page to estimate its price.
4. Explore vehicle segments in the Market Segmentation page.
5. Select clustering algorithms and visualisation methods in the Market Clustering page.

**Live App:** https://hclguvimp3autoscope-whut7nckzt5acchdcn24kv.streamlit.app/

## 🔮 Conclusion

AutoScope combines predictive analytics, unsupervised machine learning, and interactive visualisation to provide insights into the UK used car market.

The project demonstrates how machine learning can support used car price estimation, market segmentation, vehicle pattern discovery, and model explainability through an interactive web application.

---

**Project:** AutoScope – Mapping the UK Used Car Market using Clustering and Dimensionality Reduction  
**Domain:** Automotive Analytics / Used Car Marketplace  
**Developed using:** Python, Machine Learning, and Streamlit
