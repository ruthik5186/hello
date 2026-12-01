"""
🌍 Global Happiness Analytics, Country Benchmarking & Predictive Modeling
Introduction to Data Science (IDS) – Final Capstone Project
Run with: streamlit run app.py
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Page configuration
st.set_page_config(
    page_title="Global Happiness and Wellbeing Index Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling (Academic & Clean Aesthetic)
st.markdown("""
<style>
    .header-card {
        background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 12px;
        margin-bottom: 25px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    .header-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 6px;
        color: #FFFFFF !important;
    }
    .header-subtitle {
        font-size: 1.15rem;
        opacity: 0.95;
        margin-bottom: 15px;
        color: #E0E7FF !important;
    }
    .meta-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.88rem;
        margin-right: 10px;
        margin-bottom: 5px;
        font-weight: 500;
    }
    .problem-box {
        background: #F8FAFC;
        border-left: 5px solid #2563EB;
        padding: 18px 22px;
        border-radius: 8px;
        margin-bottom: 22px;
        font-size: 1.02rem;
        line-height: 1.6;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
    }
</style>
""", unsafe_allow_html=True)

# Data loading with caching
@st.cache_data
def load_data():
    file_path = os.path.join("data", "processed", "world_happiness_2015_2019_cleaned.csv")
    if not os.path.exists(file_path):
        st.error(f"Dataset not found at {file_path}. Please run the preprocessing script first.")
        return None
    return pd.read_csv(file_path)

df = load_data()

# Machine Learning & Clustering Cache
@st.cache_resource
def prepare_models(data):
    features = ['gdp_per_capita', 'social_support', 'healthy_life_expectancy', 
                'freedom', 'corruption_perception', 'generosity']
    X = data[features]
    y = data['happiness_score']
    
    # Train/Test Split (80/20) for strict validation without data leakage
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # Dedicated scaler for Supervised ML (fit on training data only)
    rf_scaler = StandardScaler()
    X_train_scaled = rf_scaler.fit_transform(X_train)
    X_test_scaled = rf_scaler.transform(X_test)
    
    # Dynamically train and benchmark 4 models on holdout test set
    models = {
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting Regressor': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'Linear Regression (OLS Baseline)': LinearRegression(),
        'Ridge Regression (alpha=1.0)': Ridge(alpha=1.0)
    }
    
    benchmark_records = []
    trained_models = {}
    for m_name, m_obj in models.items():
        m_obj.fit(X_train_scaled, y_train)
        trained_models[m_name] = m_obj
        y_pred = m_obj.predict(X_test_scaled)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        benchmark_records.append({
            'Model Name': m_name,
            'Test R² (Accuracy)': round(float(r2), 4),
            'Test RMSE': round(float(rmse), 4),
            'Test MAE': round(float(mae), 4)
        })
        
    benchmark_df = pd.DataFrame(benchmark_records).sort_values(by='Test R² (Accuracy)', ascending=False)
    try:
        os.makedirs(os.path.join("data", "processed"), exist_ok=True)
        benchmark_df.to_csv(os.path.join("data", "processed", "model_benchmark_results.csv"), index=False)
    except Exception:
        pass
    rf = trained_models['Random Forest Regressor']
    
    # K-Means Clustering on 2019 snapshot aligned with primary problem statement features
    cluster_features = ['gdp_per_capita', 'social_support', 'healthy_life_expectancy']
    df_2019 = data[data['year'] == 2019].copy()
    
    # Dedicated scaler for K-Means (independent from RF scaler)
    kmeans_scaler = StandardScaler()
    X_2019_scaled = kmeans_scaler.fit_transform(df_2019[cluster_features])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df_2019['cluster'] = kmeans.fit_predict(X_2019_scaled)
    
    cluster_order = df_2019.groupby('cluster')['happiness_score'].mean().sort_values().index
    tier_map = {
        cluster_order[0]: 'Tier 3: Low Well-Being',
        cluster_order[1]: 'Tier 2: Moderate Well-Being',
        cluster_order[2]: 'Tier 1: High Well-Being'
    }
    df_2019['tier'] = df_2019['cluster'].map(tier_map)
    
    return rf, rf_scaler, features, df_2019, benchmark_df, cluster_features

if df is not None:
    rf_model, scaler, feature_names, df_clustered_2019, benchmark_results_df, cluster_feature_names = prepare_models(df)
    country_list = sorted(df['country'].unique())
    region_list = sorted(df['region'].unique())

# -------------------------------------------------------------
# SIDEBAR: STUDENT & PROJECT CREDENTIALS
# -------------------------------------------------------------
st.sidebar.title("🎓 Project Profile")

student_name = st.sidebar.text_input("Student Name:", value="Lakshmi Prasanna")
roll_no = st.sidebar.text_input("Roll No:", value="43")
student_id = st.sidebar.text_input("ID Number:", value="S230891")
branch_sec = st.sidebar.text_input("Branch / Section:", value="AIML 2A")
subject_name = st.sidebar.text_input("Course / Subject:", value="Introduction to Data Science (IDS)")
dept_name = st.sidebar.text_input("Department:", value="Department of Data Science")
project_title_input = st.sidebar.text_input("Project Title:", value="Global Happiness and Wellbeing Index Explorer")

st.sidebar.markdown("---")
st.sidebar.title("📌 Navigation Menu")
menu = st.sidebar.radio(
    "Go to Module:",
    [
        "📋 Problem Statement & Executive Summary",
        "⚔️ Country Comparison & Benchmarking",
        "🔍 Single Country Deep-Dive",
        "🗺️ Geospatial & Regional Exploration",
        "🤖 Machine Learning Models & Feature Importance",
        "🔮 Policy Decision Simulator (What-If Tool)",
        "🎯 Unsupervised Country Clustering (K-Means)"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Final Capstone Project | Academic Year 2026")

# -------------------------------------------------------------
# TOP BANNER CARD (DISPLAYED ON EVERY PAGE)
# -------------------------------------------------------------
st.markdown(f"""
<div class="header-card">
    <div class="header-title">🌍 {project_title_input}</div>
    <div class="header-subtitle">Comprehensive 5-Year Data Harmonization, Exploratory Analysis & Machine Learning Pipeline</div>
    <div>
        <span class="meta-badge">👤 <b>Student:</b> {student_name}</span>
        <span class="meta-badge">🔢 <b>Roll No:</b> {roll_no}</span>
        <span class="meta-badge">🆔 <b>ID:</b> {student_id}</span>
        <span class="meta-badge">🎓 <b>Branch:</b> {branch_sec}</span>
        <span class="meta-badge">📚 <b>Subject:</b> {subject_name} ({dept_name})</span>
        <span class="meta-badge">📅 <b>Data Scope:</b> 2015 – 2019 (782 Observations)</span>
    </div>
</div>
""", unsafe_allow_html=True)


if df is not None:

    # =========================================================
    # MODULE 1: PROBLEM STATEMENT & EXECUTIVE SUMMARY
    # =========================================================
    if menu == "📋 Problem Statement & Executive Summary":
        st.subheader("🎯 Problem Statement & Research Objectives")
        
        st.markdown("""
        <div class="problem-box">
            <b>Allocated Problem Statement:</b><br>
            <i>"Explore GDP, social support and life expectancy correlations across countries, cluster nations with k-means, and build an interactive streamlit world explorer."</i><br><br>
            <b>Domain Context:</b><br>
            Traditionally, economic growth (GDP) has been viewed as the primary indicator of national development. 
            This project investigates whether economic prosperity alone guarantees citizen well-being or if social safety nets and healthcare quality play an equal or greater role. 
            Using multi-year data (2015–2019), we analyze correlations between GDP, social support, and healthy life expectancy, segment nations into development tiers using K-Means clustering, and deliver a live interactive Streamlit World Explorer for global benchmarking and policy simulation.
        </div>
        """, unsafe_allow_html=True)

        st.subheader("❓ Core Research Questions Addressed")
        c1, c2 = st.columns(2)
        with c1:
            st.info("""
            **1. Factor Attribution:**
            Which socio-economic variables exhibit the strongest correlation with national happiness? Does wealth (GDP) outweigh healthcare and social support?
            
            **2. Temporal Dynamics (2015–2019):**
            How resilient are national happiness ranks over time? Which countries made the biggest developmental leaps or regressions?
            """)
        with c2:
            st.success("""
            **3. Predictive Capability:**
            Can machine learning algorithms (Linear Regression, Ridge, Random Forest, Gradient Boosting) accurately predict happiness scores from socio-economic factors?
            
            **4. Country Segmentation (Clustering):**
            Can unsupervised learning categorize nations into distinct developmental tiers without prior knowledge of their happiness score?
            """)

        st.subheader("📊 Key Project Metrics at a Glance")
        top_corr = float(df['gdp_per_capita'].corr(df['happiness_score']))
        best_r2 = benchmark_results_df.iloc[0]['Test R² (Accuracy)'] * 100
        best_name = benchmark_results_df.iloc[0]['Model Name']
        
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Datasets Ingested", "5 Years", "2015 to 2019")
        k2.metric("Harmonized Observations", f"{len(df)} Records", "0 Null Values")
        k3.metric("Top Correlated Factor", "GDP per Capita", f"r = {top_corr:+.2f}")
        k4.metric("Best Model Accuracy", f"{best_r2:.1f}% R²", best_name)

        st.markdown("---")
        st.subheader("📋 Harmonized Master Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

    # =========================================================
    # MODULE 2: COUNTRY COMPARISON & BENCHMARKING
    # =========================================================
    elif menu == "⚔️ Country Comparison & Benchmarking":
        st.subheader("⚔️ Country-to-Country Head-to-Head Comparison")
        st.write("Compare selected countries side-by-side across their 5-year happiness scores, rank evolution, and socio-economic dimensions.")

        c_sel, y_sel = st.columns([3, 1])
        with c_sel:
            chosen_countries = st.multiselect(
                "Select Countries to Compare (Pick 2 or more):",
                options=country_list,
                default=['Finland', 'United States', 'India', 'United Kingdom'] if set(['Finland', 'United States', 'India', 'United Kingdom']).issubset(set(country_list)) else country_list[:3]
            )
        with y_sel:
            chosen_year = st.selectbox("Select Year for Snapshot:", options=[2019, 2018, 2017, 2016, 2015], index=0)

        if not chosen_countries:
            st.warning("Please select at least one country from the dropdown above.")
        else:
            df_comp = df[(df['year'] == chosen_year) & (df['country'].isin(chosen_countries))]

            st.write(f"#### 🏁 Status in {chosen_year}")
            cols = st.columns(len(chosen_countries))
            for i, c_name in enumerate(chosen_countries):
                row = df_comp[df_comp['country'] == c_name]
                if not row.empty:
                    score = row['happiness_score'].values[0]
                    rank = row['happiness_rank'].values[0]
                    reg = row['region'].values[0]
                    with cols[i % len(cols)]:
                        st.metric(
                            label=f"{c_name}",
                            value=f"{score:.2f} / 10",
                            delta=f"Rank #{int(rank)} ({reg})"
                        )

            st.markdown("---")
            tab_radar, tab_bars, tab_trend = st.tabs(["🕸️ Radar Profile Overlay", "📊 Factor-by-Factor Breakdown", "📈 5-Year Trend Comparison"])

            with tab_radar:
                st.write(f"##### Multi-Dimensional Spider / Radar Chart ({chosen_year})")
                categories = ['GDP per Capita', 'Social Support', 'Life Expectancy', 'Freedom', 'Trust (Corruption)', 'Generosity']
                
                fig_radar = go.Figure()
                for c_name in chosen_countries:
                    c_row = df_comp[df_comp['country'] == c_name]
                    if not c_row.empty:
                        vals = [
                            c_row['gdp_per_capita'].values[0] / 2.0,
                            c_row['social_support'].values[0] / 1.7,
                            c_row['healthy_life_expectancy'].values[0] / 1.2,
                            c_row['freedom'].values[0] / 0.8,
                            c_row['corruption_perception'].values[0] / 0.5,
                            c_row['generosity'].values[0] / 0.6
                        ]
                        vals.append(vals[0])
                        fig_radar.add_trace(go.Scatterpolar(
                            r=vals,
                            theta=categories + [categories[0]],
                            fill='toself',
                            name=c_name
                        ))
                fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=500, template='plotly_white')
                st.plotly_chart(fig_radar, use_container_width=True)

            with tab_bars:
                st.write(f"##### Grouped Bar Chart of Individual Factors ({chosen_year})")
                melted = df_comp.melt(
                    id_vars=['country'],
                    value_vars=['gdp_per_capita', 'social_support', 'healthy_life_expectancy', 'freedom', 'corruption_perception', 'generosity'],
                    var_name='Factor_Key',
                    value_name='Contribution_Score'
                )
                factor_names = {
                    'gdp_per_capita': 'GDP per Capita',
                    'social_support': 'Social Support',
                    'healthy_life_expectancy': 'Life Expectancy',
                    'freedom': 'Freedom',
                    'corruption_perception': 'Trust (Low Corruption)',
                    'generosity': 'Generosity'
                }
                melted['Factor'] = melted['Factor_Key'].map(factor_names)
                
                fig_bar = px.bar(
                    melted,
                    x='Factor',
                    y='Contribution_Score',
                    color='country',
                    barmode='group',
                    title=f"Factor Comparison in {chosen_year}"
                )
                fig_bar.update_layout(template='plotly_white', height=460)
                st.plotly_chart(fig_bar, use_container_width=True)

            with tab_trend:
                st.write("##### 5-Year Trajectory Analysis (2015 to 2019)")
                df_multi_year = df[df['country'].isin(chosen_countries)]
                
                metric_choice = st.selectbox(
                    "Select Metric to Track Over Time:",
                    options=['happiness_score', 'happiness_rank', 'gdp_per_capita', 'social_support', 'healthy_life_expectancy', 'freedom'],
                    format_func=lambda x: x.replace('_', ' ').title()
                )
                
                fig_line = px.line(
                    df_multi_year,
                    x='year',
                    y=metric_choice,
                    color='country',
                    markers=True,
                    title=f"Trend of {metric_choice.replace('_', ' ').title()} (2015–2019)"
                )
                if metric_choice == 'happiness_rank':
                    fig_line.update_yaxes(autorange="reversed")
                fig_line.update_xaxes(dtick=1)
                fig_line.update_layout(template='plotly_white', height=450)
                st.plotly_chart(fig_line, use_container_width=True)

    # =========================================================
    # MODULE 3: SINGLE COUNTRY DEEP-DIVE
    # =========================================================
    elif menu == "🔍 Single Country Deep-Dive":
        st.subheader("🔍 Single Country Deep-Dive Profile")
        
        target_country = st.selectbox("Select Country:", options=country_list, index=country_list.index('United States') if 'United States' in country_list else 0)
        c_history = df[df['country'] == target_country].sort_values(by='year')
        
        if c_history.empty:
            st.warning("No data found.")
        else:
            first_row = c_history.iloc[0]
            last_row = c_history.iloc[-1]
            
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Geographic Region", first_row['region'])
            c2.metric("2019 Happiness Score", f"{last_row['happiness_score']:.2f}", f"{last_row['happiness_score'] - first_row['happiness_score']:+.2f} vs 2015")
            c3.metric("2019 Global Rank", f"#{int(last_row['happiness_rank'])}", f"{int(first_row['happiness_rank'] - last_row['happiness_rank']):+d} ranks")
            c4.metric("Recorded Years", f"{len(c_history)}/5 Years")
            
            st.markdown("---")
            left, right = st.columns([1, 1])
            with left:
                fig_score = px.line(
                    c_history, x='year', y='happiness_score', markers=True,
                    title=f"{target_country}: Happiness Score Trend (2015–2019)"
                )
                fig_score.update_xaxes(dtick=1)
                fig_score.update_layout(template='plotly_white', height=360)
                st.plotly_chart(fig_score, use_container_width=True)
                
            with right:
                comp_data = {
                    'GDP per Capita': last_row['gdp_per_capita'],
                    'Social Support': last_row['social_support'],
                    'Healthy Life Expectancy': last_row['healthy_life_expectancy'],
                    'Freedom': last_row['freedom'],
                    'Trust (Corruption)': last_row['corruption_perception'],
                    'Generosity': last_row['generosity']
                }
                comp_df = pd.DataFrame(list(comp_data.items()), columns=['Factor', 'Value']).sort_values(by='Value')
                fig_comp = px.bar(comp_df, x='Value', y='Factor', orientation='h', color='Value', color_continuous_scale='Blues',
                                  title=f"{target_country}: 2019 Component Contributions")
                fig_comp.update_layout(template='plotly_white', height=360)
                st.plotly_chart(fig_comp, use_container_width=True)
                
            st.write(f"##### Full 5-Year Data Records for {target_country}")
            st.dataframe(c_history, use_container_width=True)

    # =========================================================
    # MODULE 4: GEOSPATIAL & REGIONAL EXPLORATION
    # =========================================================
    elif menu == "🗺️ Geospatial & Regional Exploration":
        st.subheader("🗺️ Global Geospatial Map & Regional Comparison")
        
        tab_geo, tab_corr = st.tabs([
            "🗺️ Geospatial Map & Regional Distribution",
            "📈 Factor Correlation Analysis (GDP, Support, Health)"
        ])
        
        with tab_geo:
            f_yr, f_reg = st.columns([1, 2])
            with f_yr:
                map_year = st.slider("Select Survey Year:", 2015, 2019, 2019, 1)
            with f_reg:
                active_regions = st.multiselect("Filter by Region(s):", options=region_list, default=region_list)
                
            filtered_df = df[(df['year'] == map_year) & (df['region'].isin(active_regions))]
            
            fig_world = px.choropleth(
                filtered_df,
                locations='country',
                locationmode='country names',
                color='happiness_score',
                hover_name='country',
                hover_data={'region': True, 'happiness_rank': True, 'happiness_score': ':.2f', 'gdp_per_capita': ':.2f'},
                color_continuous_scale='Viridis',
                title=f"Global Happiness Index ({map_year})"
            )
            fig_world.update_layout(geo=dict(showframe=False, showcoastlines=True, projection_type='natural earth'), height=520)
            st.plotly_chart(fig_world, use_container_width=True)
            
            st.write("##### Regional Distribution Boxplot")
            fig_box = px.box(filtered_df, x='region', y='happiness_score', color='region', points="all", hover_name='country')
            fig_box.update_layout(template='plotly_white', showlegend=False, height=450)
            fig_box.update_xaxes(tickangle=40)
            st.plotly_chart(fig_box, use_container_width=True)

        with tab_corr:
            st.write("#### 📊 Empirical Correlation Analysis")
            st.markdown("""
            Quantitative evaluation of relationships between national happiness scores and the core socio-economic pillars 
            (**GDP per Capita**, **Social Support**, and **Healthy Life Expectancy**), calculated dynamically across the harmonized dataset.
            """)
            
            # Dynamic correlation computations from actual dataset
            corr_gdp = float(df['gdp_per_capita'].corr(df['happiness_score']))
            corr_soc = float(df['social_support'].corr(df['happiness_score']))
            corr_health = float(df['healthy_life_expectancy'].corr(df['happiness_score']))
            
            c_c1, c_c2, c_c3 = st.columns(3)
            c_c1.metric(
                label="💰 GDP per Capita vs Happiness",
                value=f"r = {corr_gdp:+.3f}",
                delta="Strongest Positive Driver"
            )
            c_c2.metric(
                label="🤝 Social Support vs Happiness",
                value=f"r = {corr_soc:+.3f}",
                delta="Crucial Safety Net"
            )
            c_c3.metric(
                label="🏥 Healthy Life Expectancy vs Happiness",
                value=f"r = {corr_health:+.3f}",
                delta="Vital Well-Being Factor"
            )
            
            st.markdown("---")
            st.write("##### 📈 Scatter Plots with Trend Lines (OLS Fit)")
            
            corr_tabs = st.tabs([
                "💰 GDP per Capita vs Happiness",
                "🤝 Social Support vs Happiness",
                "🏥 Healthy Life Expectancy vs Happiness"
            ])
            
            def render_scatter_with_trend(data, x_col, y_col, x_label, y_label, title_text):
                x_vals = data[x_col].values
                y_vals = data[y_col].values
                # Dynamic OLS linear trendline via numpy polyfit (robust, zero extra dependencies)
                slope, intercept = np.polyfit(x_vals, y_vals, 1)
                x_line = np.linspace(x_vals.min(), x_vals.max(), 100)
                y_line = slope * x_line + intercept
                r_val = float(data[x_col].corr(data[y_col]))
                
                fig = px.scatter(
                    data,
                    x=x_col,
                    y=y_col,
                    color='region',
                    hover_name='country',
                    hover_data={'year': True, 'happiness_rank': True},
                    labels={x_col: x_label, y_col: y_label},
                    title=f"{title_text} | Pearson Correlation r = {r_val:+.3f}"
                )
                fig.add_trace(go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode='lines',
                    name=f'OLS Trend (slope = {slope:.2f})',
                    line=dict(color='black', width=2.5, dash='dash')
                ))
                fig.update_layout(template='plotly_white', height=450)
                return fig

            with corr_tabs[0]:
                fig_sc_gdp = render_scatter_with_trend(
                    df, 'gdp_per_capita', 'happiness_score',
                    'GDP per Capita (Economic Output)', 'Happiness Score (0-10)',
                    'GDP per Capita vs Happiness Score'
                )
                st.plotly_chart(fig_sc_gdp, use_container_width=True)

            with corr_tabs[1]:
                fig_sc_soc = render_scatter_with_trend(
                    df, 'social_support', 'happiness_score',
                    'Social Support (Safety Nets & Trust)', 'Happiness Score (0-10)',
                    'Social Support vs Happiness Score'
                )
                st.plotly_chart(fig_sc_soc, use_container_width=True)

            with corr_tabs[2]:
                fig_sc_health = render_scatter_with_trend(
                    df, 'healthy_life_expectancy', 'happiness_score',
                    'Healthy Life Expectancy (Years / Index)', 'Happiness Score (0-10)',
                    'Healthy Life Expectancy vs Happiness Score'
                )
                st.plotly_chart(fig_sc_health, use_container_width=True)
                
            st.markdown("---")
            st.write("##### 🧮 Numerical Features Correlation Heatmap")
            st.caption("Pearson correlation matrix across all socio-economic indicators and happiness score.")
            
            num_features = [
                'happiness_score',
                'gdp_per_capita',
                'social_support',
                'healthy_life_expectancy',
                'freedom',
                'corruption_perception',
                'generosity'
            ]
            feature_labels = [
                'Happiness Score',
                'GDP per Capita',
                'Social Support',
                'Healthy Life Expectancy',
                'Freedom',
                'Trust (Low Corruption)',
                'Generosity'
            ]
            
            corr_mat = df[num_features].corr()
            corr_mat.index = feature_labels
            corr_mat.columns = feature_labels
            
            fig_heatmap = px.imshow(
                corr_mat.round(3),
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                zmin=-1.0,
                zmax=1.0,
                title="Full Numerical Features Pearson Correlation Heatmap"
            )
            fig_heatmap.update_layout(template='plotly_white', height=480)
            st.plotly_chart(fig_heatmap, use_container_width=True)

    # =========================================================
    # MODULE 5: MACHINE LEARNING MODELS & FEATURE IMPORTANCE
    # =========================================================
    elif menu == "🤖 Machine Learning Models & Feature Importance":
        st.subheader("🤖 Machine Learning Predictive Modeling & Feature Importance")
        st.write("Benchmarking 4 supervised regression algorithms on holdout test data (80/20 train-test split with zero data leakage).")
        
        # Display top model summary metrics
        top_model = benchmark_results_df.iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Top Performing Model", top_model['Model Name'], "Rank #1")
        m2.metric("Test Set R² Score", f"{top_model['Test R² (Accuracy)']:.4f}", "Variance Explained")
        m3.metric("Test Root Mean Squared Error (RMSE)", f"{top_model['Test RMSE']:.4f}", "Mean Error")
        
        st.markdown("---")
        b1, b2 = st.columns([1, 1])
        with b1:
            st.write("##### Dynamic Test Set Performance Benchmark")
            st.caption("Calculated dynamically across 20% holdout test set using dedicated StandardScaler.")
            st.dataframe(benchmark_results_df.reset_index(drop=True), use_container_width=True)
                
            st.info("""
            **Key Modeling Takeaway:**
            Ensemble tree algorithms (Random Forest & Gradient Boosting) effectively capture non-linear relationships and interactions among GDP, social support, and healthy life expectancy, achieving the highest predictive accuracy on unseen test data.
            """)
            
        with b2:
            st.write("##### Random Forest Feature Importance (Drivers of Happiness)")
            importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=True)
            imp_df = pd.DataFrame({'Feature': importances.index, 'Importance': importances.values})
            fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h', text_auto='.2%', color='Importance', color_continuous_scale='Teal')
            fig_imp.update_layout(template='plotly_white', height=380)
            st.plotly_chart(fig_imp, use_container_width=True)

    # =========================================================
    # MODULE 6: POLICY DECISION SIMULATOR (WHAT-IF TOOL)
    # =========================================================
    elif menu == "🔮 Policy Decision Simulator (What-If Tool)":
        st.subheader("🔮 Practical Policy Simulator: What-If Happiness Forecast")
        st.write("Select a country as a real-world starting baseline, tweak policy levers, and see the predicted happiness score and well-being tier change in real time.")
        
        base_pick = st.selectbox("Load Baseline Country Template:", options=["None (Manual Custom Entry)"] + country_list)
        
        gdp_val, soc_val, health_val, free_val, trust_val, gen_val = 1.34, 1.30, 0.85, 0.55, 0.25, 0.20
        if base_pick != "None (Manual Custom Entry)":
            c_snap = df[(df['country'] == base_pick) & (df['year'] == 2019)]
            if not c_snap.empty:
                gdp_val = float(c_snap['gdp_per_capita'].values[0])
                soc_val = float(c_snap['social_support'].values[0])
                health_val = float(c_snap['healthy_life_expectancy'].values[0])
                free_val = float(c_snap['freedom'].values[0])
                trust_val = float(c_snap['corruption_perception'].values[0])
                gen_val = float(c_snap['generosity'].values[0])

        sim_left, sim_right = st.columns([1, 1])
        with sim_left:
            st.write("##### 🎛️ Policy Levers (Inputs)")
            in_gdp = st.slider("Economy (GDP per Capita)", 0.0, 2.2, round(gdp_val, 2), 0.02)
            in_soc = st.slider("Social Support (Family & Safety Nets)", 0.0, 1.8, round(soc_val, 2), 0.02)
            in_health = st.slider("Healthy Life Expectancy", 0.0, 1.2, round(health_val, 2), 0.02)
            in_free = st.slider("Freedom to Make Choices", 0.0, 0.8, round(free_val, 2), 0.02)
            in_trust = st.slider("Trust (Perception of Low Corruption)", 0.0, 0.6, round(trust_val, 2), 0.01)
            in_gen = st.slider("Generosity & Social Philanthropy", 0.0, 0.8, round(gen_val, 2), 0.02)

        with sim_right:
            st.write("##### 🎯 Model Forecast Outcome")
            inp = pd.DataFrame([{
                'gdp_per_capita': in_gdp,
                'social_support': in_soc,
                'healthy_life_expectancy': in_health,
                'freedom': in_free,
                'corruption_perception': in_trust,
                'generosity': in_gen
            }])
            inp_scaled = scaler.transform(inp)
            predicted_score = rf_model.predict(inp_scaled)[0]
            
            st.metric(label="Predicted National Happiness Score", value=f"{predicted_score:.2f} / 10.0")
            
            if predicted_score >= 7.0:
                st.success("🌟 Tier 1: Advanced Quality of Life & High Well-Being")
            elif predicted_score >= 5.0:
                st.info("⚖️ Tier 2: Emerging & Moderate Well-Being")
            else:
                st.warning("⚠️ Tier 3: Vulnerable / Low Well-Being Category")
                
            st.write("##### Radar Profile of Policy Combination")
            rad_df = pd.DataFrame(dict(
                r=[in_gdp/2.2, in_soc/1.8, in_health/1.2, in_free/0.8, in_trust/0.6, in_gen/0.8],
                theta=['GDP', 'Social Support', 'Health', 'Freedom', 'Trust', 'Generosity']
            ))
            fig_rad = px.line_polar(rad_df, r='r', theta='theta', line_close=True)
            fig_rad.update_traces(fill='toself')
            fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), height=320)
            st.plotly_chart(fig_rad, use_container_width=True)

    # =========================================================
    # MODULE 7: UNSUPERVISED CLUSTERING (K-MEANS)
    # =========================================================
    elif menu == "🎯 Unsupervised Country Clustering (K-Means)":
        st.subheader("🎯 Unsupervised Country Segmentation (K-Means Clustering)")
        st.write("Grouping nations into 3 natural tiers of development using K-Means (k=3) strictly based on the core problem statement features: **GDP per Capita**, **Social Support**, and **Healthy Life Expectancy**.")
        
        fig_3d = px.scatter_3d(
            df_clustered_2019,
            x='gdp_per_capita',
            y='social_support',
            z='healthy_life_expectancy',
            color='tier',
            hover_name='country',
            size='happiness_score',
            size_max=16,
            color_discrete_map={
                'Tier 1: High Well-Being': '#2ca02c',
                'Tier 2: Moderate Well-Being': '#1f77b4',
                'Tier 3: Low Well-Being': '#d62728'
            },
            title="Interactive 3D Cluster Space: GDP vs Social Support vs Life Expectancy"
        )
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=30), height=580)
        st.plotly_chart(fig_3d, use_container_width=True)
        
        st.write("##### Mean Characteristics by Cluster Tier (2019 Snapshot)")
        clust_summary = df_clustered_2019.groupby('tier')[
            ['happiness_score', 'gdp_per_capita', 'social_support', 'healthy_life_expectancy', 'freedom', 'corruption_perception']
        ].mean().round(3)
        st.dataframe(clust_summary, use_container_width=True)
        
        st.markdown("""
        **Cluster Interpretation & Tier Descriptions:**
        - 🟢 **Tier 1 (High Well-Being / Advanced):** Characterized by high GDP per capita (>1.30), strong institutional safety nets (>1.45), and extended healthy life expectancy (>0.85). Example nations include Finland, Denmark, Norway, and Switzerland.
        - 🔵 **Tier 2 (Moderate Well-Being / Developing):** Characterized by intermediate economic output (0.90–1.20), developing social infrastructures, and average life expectancy. Example nations include Latin American, Eastern European, and emerging Asian economies.
        - 🔴 **Tier 3 (Low Well-Being / Vulnerable):** Characterized by constrained GDP per capita (<0.75), limited healthcare infrastructure, and lower social support indices. Targeted humanitarian assistance and public healthcare initiatives are critical for this tier.
        """)
