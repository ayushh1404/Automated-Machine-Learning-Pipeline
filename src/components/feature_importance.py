import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

ARTIFACTS_DIR = "artifacts"
TRAIN_CSV = os.path.join(ARTIFACTS_DIR, "transformed_train.csv")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.pkl")  # Change to your actual saved model path
TARGET_COLUMN = "target"  # Change this to match your target column name


class FeatureImportance:
    def __init__(self, train_csv=TRAIN_CSV, model_path=MODEL_PATH, target_col=TARGET_COLUMN):
        self.train_csv = train_csv
        self.model_path = model_path
        self.target_col = target_col

    def compute_feature_importance(self, top_n=20):
        if not os.path.exists(self.train_csv):
            raise FileNotFoundError(f"Transformed train CSV not found at {self.train_csv}")
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at {self.model_path}")

        # Load transformed data
        df = pd.read_csv(self.train_csv)
        if self.target_col not in df.columns:
            raise ValueError(f"Target column '{self.target_col}' not found in transformed train CSV")

        X = df.drop(columns=[self.target_col])
        feature_names = X.columns.tolist()

        # Load trained model
        model = joblib.load(self.model_path)

        # Get feature importance depending on model type
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()
        else:
            raise ValueError("Model does not support feature importance extraction")

        # Create importance DataFrame
        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        # Save to CSV
        fi_csv_path = os.path.join(ARTIFACTS_DIR, "feature_importance.csv")
        importance_df.to_csv(fi_csv_path, index=False)

        # Plot top N features
        top_features = importance_df.head(top_n)
        plt.figure(figsize=(10, 6))
        plt.barh(top_features["Feature"], top_features["Importance"])
        plt.gca().invert_yaxis()
        plt.xlabel("Importance")
        plt.title("Top Feature Importances")
        plt.tight_layout()
        fi_plot_path = os.path.join(ARTIFACTS_DIR, "feature_importance.png")
        plt.savefig(fi_plot_path)
        plt.close()

        return importance_df, fi_csv_path, fi_plot_path


if __name__ == "__main__":
    fi = FeatureImportance(
        train_csv=TRAIN_CSV,
        model_path=MODEL_PATH,
        target_col=TARGET_COLUMN
    )
    df, csv_path, plot_path = fi.compute_feature_importance(top_n=20)
    print(f"Feature importance saved to: {csv_path}")
    print(f"Feature importance plot saved to: {plot_path}")
