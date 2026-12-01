# 🌍 Global Happiness and Wellbeing Index Explorer
### Introduction to Data Science (IDS) – Final Capstone Project

---

## 📖 Problem Statement
> *"Explore GDP, social support and life expectancy correlations across countries, cluster nations with k-means, and build an interactive streamlit world explorer."*

---

## 📌 Project Overview
This project performs an end-to-end data science study of the **World Happiness Report** across five consecutive years (2015–2019). It covers multi-year data ingestion, schema harmonization, missing value imputation, practical interactive exploratory data analysis, predictive machine learning modeling, and unsupervised country clustering.

---

## 📁 Repository Structure
```text
Global_happiness_ids_project/
│
├── data/
│   ├── raw/                              # Original untouched 2015-2019 CSV files
│   │   ├── 2015.csv
│   │   ├── 2016.csv
│   │   ├── 2017.csv
│   │   ├── 2018.csv
│   │   └── 2019.csv
│   └── processed/                        # Cleaned analytical datasets
│       ├── world_happiness_2015_2019_cleaned.csv
│       └── model_benchmark_results.csv
│
├── notebooks/
│   └── happiness_analysis.ipynb          # Master interactive Jupyter Notebook
│
├── src/
│   └── preprocessing.py                  # Standalone data harmonization module
│
├── requirements.txt                      # Project dependencies
└── README.md                             # Documentation & instructions
```

---

## 🛠️ Step-by-Step Methodology
1. **Multi-Year Preprocessing & Harmonization**:
   - Reconciled mismatched column headers across 2015–2019.
   - Built a 2015/2016 reference lookup table to impute missing `region` values in 2017–2019.
   - Standardized international country names to canonical formats.
   - Imputed isolated missing corruption perception in 2018 (UAE) using adjacent-year historical means.
2. **Exploratory Data Analysis (EDA) with Interactive Plotly Visualizations**:
   - Live Global Choropleth World Map.
   - Animated Time-Trajectory (2015 to 2019) bubble plot.
   - Correlation Matrix Heatmap.
   - Regional Happiness Boxplots.
3. **Machine Learning Predictive Modeling**:
   - Benchmarked 4 regression algorithms: Linear Regression, Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor.
   - Evaluated models using $R^2$, RMSE, and MAE.
   - Random Forest achieved test $R^2 \approx 0.79$, with GDP per capita, Social Support, and Healthy Life Expectancy driving over 75% of happiness.
4. **Unsupervised Learning (K-Means Clustering)**:
   - Segmented nations into 3 well-being tiers (High, Moderate, Low) visualized in interactive 3D feature space.
5. **Practical Prediction Simulator**:
   - Interactive decision-making function predicting happiness scores from hypothetical socio-economic policy inputs.

---

## 🚀 How to Run in VS Code
1. Open this project folder in **VS Code**:
   ```powershell
   cd "c:\Users\LAKSHMI PRASANNA\Desktop\Global_happiness_ids_project"
   code .
   ```
2. Install required packages:
   ```powershell
   pip install -r requirements.txt
   ```
3. Open `notebooks/happiness_analysis.ipynb`.
4. Select your Python kernel in the top-right and click **Run All**.
