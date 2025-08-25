import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from src.exception import CustomException
from src.logger import logging

class DataIngestion:
    def __init__(self):
        self.raw_data_path = os.path.join("artifacts", "data.csv")
        self.train_data_path = os.path.join("artifacts", "train.csv")
        self.test_data_path = os.path.join("artifacts", "test.csv")

    def initiate_data_ingestion(self, file_path: str, target_column: str):
        logging.info("Starting data ingestion process")
        try:
            # Load data
            df = pd.read_csv(file_path)
            logging.info(f"Data loaded successfully from {file_path}")

            # Save raw data
            os.makedirs(os.path.dirname(self.raw_data_path), exist_ok=True)
            df.to_csv(self.raw_data_path, index=False)
            logging.info(f"Raw data saved at {self.raw_data_path}")

            # Split
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)
            train_set.to_csv(self.train_data_path, index=False)
            test_set.to_csv(self.test_data_path, index=False)
            logging.info("Train-test split completed")

            # Return file paths as strings
            return self.train_data_path, self.test_data_path

        except Exception as e:
            raise CustomException(e, sys)
