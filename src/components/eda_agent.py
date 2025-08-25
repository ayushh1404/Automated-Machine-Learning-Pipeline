import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import traceback
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

def data_visualization_agent(data):
    """
    Automated Visualization Agent with robust error handling and debugging
    """
    try:
        if data is None:
            st.error("No data available for visualization")
            return None

        st.header("5. Data Visualization")

        # Let user choose target column
        target_col = st.selectbox("Select target column for visualization:", data.columns)

        # Detect numeric and categorical columns
        numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = data.select_dtypes(exclude=[np.number]).columns.tolist()

        # Remove target column from lists
        numeric_features = [col for col in numeric_features if col != target_col]
        categorical_features = [col for col in categorical_features if col != target_col]

        # Visualization selection
        selected_viz = st.multiselect(
            "Select visualizations to generate:",
            options=[
                "Target Distribution",
                "Numerical Relationships",
                "Categorical Analysis",
                "Correlation Matrix",
                "Interactive Scatter"
            ],
            default=["Target Distribution", "Numerical Relationships"]
        )

        with st.expander("📊 Visualization Dashboard", expanded=True):

            # 1. Target Distribution
            if "Target Distribution" in selected_viz:
                try:
                    st.write("### Target Distribution")
                    if data[target_col].nunique() < 10:
                        fig = px.histogram(data, x=target_col, title="Target Class Distribution")
                    else:
                        fig = px.histogram(data, x=target_col, marginal="box", title="Target Value Distribution")
                    st.plotly_chart(fig)
                except Exception as e:
                    st.error(f"Target Distribution Error: {e}")

            # 2. Numerical Relationships
            if "Numerical Relationships" in selected_viz and numeric_features:
                try:
                    st.write("### Numerical Feature Relationships")
                    num_feature = st.selectbox("Select numerical feature:", numeric_features)
                    if data[target_col].nunique() == 2:
                        fig = px.box(data, x=target_col, y=num_feature,
                                     title=f"{num_feature} vs {target_col}")
                    else:
                        fig = px.scatter(data, x=num_feature, y=target_col, trendline="ols",
                                         title=f"{num_feature} vs {target_col}")
                    st.plotly_chart(fig)
                except Exception as e:
                    st.error(f"Numerical Relationships Error: {e}")

            # 3. Categorical Analysis
            if "Categorical Analysis" in selected_viz and categorical_features:
                try:
                    st.write("### Categorical Feature Analysis")
                    cat_feature = st.selectbox("Select categorical feature:", categorical_features)
                    if data[target_col].nunique() == 2:
                        fig = px.histogram(data, x=cat_feature, color=target_col, barmode="group",
                                           title=f"{cat_feature} vs {target_col}")
                    else:
                        fig = px.box(data, x=cat_feature, y=target_col,
                                     title=f"{cat_feature} vs {target_col}")
                    st.plotly_chart(fig)
                except Exception as e:
                    st.error(f"Categorical Analysis Error: {e}")

            # 4. Correlation Matrix (numeric only)
            if "Correlation Matrix" in selected_viz and len(numeric_features) > 1:
                try:
                    st.write("### Feature Correlation Matrix")
                    corr_data = data[numeric_features + [target_col]].select_dtypes(include=[np.number]).dropna()
                    corr_matrix = corr_data.corr()
                    fig = px.imshow(corr_matrix, text_auto=True, title="Feature Correlation Heatmap")
                    st.plotly_chart(fig)
                except Exception as e:
                    st.error(f"Correlation Matrix Error: {e}")

            # 5. Interactive Scatter
            if "Interactive Scatter" in selected_viz and len(numeric_features) >= 2:
                try:
                    st.write("### Interactive Scatter Plot")
                    col1, col2 = st.columns(2)
                    with col1:
                        x_feature = st.selectbox("X-axis feature:", numeric_features)
                    with col2:
                        y_feature = st.selectbox("Y-axis feature:", numeric_features)

                    fig = px.scatter(data, x=x_feature, y=y_feature, color=target_col,
                                     title=f"{x_feature} vs {y_feature}")
                    st.plotly_chart(fig)
                except Exception as e:
                    st.error(f"Scatter Plot Error: {e}")

        return True

    except Exception as e:
        st.error(f"Visualization Error: {str(e)}")
        return None
