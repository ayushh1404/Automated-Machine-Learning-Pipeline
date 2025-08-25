import streamlit as st
import pandas as pd
import tempfile
import os
import matplotlib.pyplot as plt

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.eda_agent import data_visualization_agent  # new EDA module
from src.components.feature_importance import FeatureImportance  # ✅ new import

# ---------------- Dark Theme ----------------
st.set_page_config(page_title="Auto ML Pipeline", layout="wide")
st.markdown("""
    <style>
    body {
        background-color: #0e1117;
        color: white;
    }
    .stApp {
        background-color: #0e1117;
    }
    </style>
""", unsafe_allow_html=True)

st.title("⚡ Auto ML Pipeline")

# Step 1: Upload file
uploaded_file = st.file_uploader("📂 Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("### 📊 Preview of Uploaded Data")
    st.dataframe(df.head())

    # Step 2: Run EDA before model training
    st.subheader("🔍 Exploratory Data Analysis")
    eda_report = data_visualization_agent(df)

    st.markdown("---")

    # Step 3: Select target variable
    st.subheader("🎯 Model Training")
    target_column = st.selectbox("Select your target variable for training:", df.columns)

    # Step 4: Run Pipeline
    if st.button("🚀 Run Pipeline"):
        with st.spinner("Processing... Please wait..."):
            # Save uploaded file to a temporary location
            with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp_file:
                tmp_file.write(uploaded_file.getbuffer())
                temp_file_path = tmp_file.name

            # Data ingestion
            ingestion = DataIngestion()
            train_path, test_path = ingestion.initiate_data_ingestion(temp_file_path, target_column)

            # Data transformation (saves transformed CSVs)
            transformation = DataTransformation()
            train_arr, test_arr, _ = transformation.initiate_data_transformation(
                train_path, test_path, target_column
            )

            # Model training
            trainer = ModelTrainer()
            score, model_name, model_report = trainer.initiate_model_trainer_auto(
                train_arr, test_arr, target_column, df
            )

            st.success(f"✅ Pipeline completed!\n\n**Best Model:** {model_name}\n**Score:** {score:.4f}")

            # Plot model scores
            fig, ax = plt.subplots()
            ax.bar(model_report.keys(), model_report.values(), color='skyblue')
            ax.set_ylabel("Score")
            ax.set_xlabel("Model")
            ax.set_title("Model Comparison")
            plt.xticks(rotation=45)
            st.pyplot(fig)

            # ✅ Feature Importance Section
            try:
                st.subheader("📌 Feature Importance")
                fi = FeatureImportance(
                    train_csv="artifacts/transformed_train.csv",
                    model_path="artifacts/model.pkl",  # Make sure your trainer saves here
                    target_col=target_column
                )
                importance_df, csv_path, plot_path = fi.compute_feature_importance(top_n=10)

                st.write("### Top Features")
                st.dataframe(importance_df.head(10))

                # Display saved plot
                st.image(plot_path)

            except Exception as e:
                st.error(f"Error computing feature importance: {e}")

        # Clean up temp file
        os.remove(temp_file_path)
