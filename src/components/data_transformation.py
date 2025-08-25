import os
import sys
import pandas as pd
import numpy as np
from dataclasses import dataclass

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path: str = os.path.join("artifacts", "preprocessor.pkl")
    transformed_train_path: str = os.path.join("artifacts", "transformed_train.csv")
    transformed_test_path: str = os.path.join("artifacts", "transformed_test.csv")


class DataTransformation:
    def __init__(self):
        self.config = DataTransformationConfig()

    def initiate_data_transformation(self, train_path, test_path, target_column):
        try:
            logging.info("Starting data transformation")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and test data loaded successfully")

            if target_column not in train_df.columns:
                raise CustomException(f"Target column '{target_column}' not found in training data", sys)

            # Separate features and target
            input_features_train = train_df.drop(columns=[target_column])
            target_train = train_df[target_column]

            input_features_test = test_df.drop(columns=[target_column])
            target_test = test_df[target_column]

            # Detect column types
            numerical_features = input_features_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
            categorical_features = input_features_train.select_dtypes(include=["object", "category"]).columns.tolist()

            logging.info(f"Numerical features: {numerical_features}")
            logging.info(f"Categorical features: {categorical_features}")

            # Define preprocessing for numeric and categorical data
            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            cat_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ("scaler", StandardScaler())
            ])

            # Combine into ColumnTransformer
            preprocessor = ColumnTransformer(transformers=[
                ("num", num_pipeline, numerical_features),
                ("cat", cat_pipeline, categorical_features)
            ])

            # Fit-transform train, transform test
            input_feature_train_arr = preprocessor.fit_transform(input_features_train)
            input_feature_test_arr = preprocessor.transform(input_features_test)

            # Save preprocessor object
            save_object(file_path=self.config.preprocessor_obj_file_path, obj=preprocessor)
            logging.info("Preprocessing object saved successfully")

            # Build feature name list
            numeric_feature_names = numerical_features
            categorical_feature_names = []
            if categorical_features:
                onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
                if hasattr(onehot, "categories_"):
                    categorical_feature_names = list(onehot.get_feature_names_out(categorical_features))

            feature_names = numeric_feature_names + categorical_feature_names

            # Save transformed CSVs with original target values
            train_trans_df = pd.DataFrame(input_feature_train_arr, columns=feature_names)
            train_trans_df[target_column] = target_train.values
            train_trans_df.to_csv(self.config.transformed_train_path, index=False)

            test_trans_df = pd.DataFrame(input_feature_test_arr, columns=feature_names)
            test_trans_df[target_column] = target_test.values
            test_trans_df.to_csv(self.config.transformed_test_path, index=False)

            logging.info(f"Transformed train data saved at {self.config.transformed_train_path}")
            logging.info(f"Transformed test data saved at {self.config.transformed_test_path}")

            # Return NumPy arrays (features + raw target)
            train_arr = np.hstack((input_feature_train_arr, np.array(target_train).reshape(-1, 1)))
            test_arr = np.hstack((input_feature_test_arr, np.array(target_test).reshape(-1, 1)))

            return train_arr, test_arr, self.config.preprocessor_obj_file_path

        except Exception as e:
            raise CustomException(e, sys)
