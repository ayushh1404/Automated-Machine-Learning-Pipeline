import os
import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from xgboost import XGBRegressor, XGBClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import (
    save_object,
    evaluate_models_regression,
    evaluate_models_classification
)


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    # ------------------ REGRESSION ------------------
    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "Random Forest": RandomForestRegressor(),
                "Decision Tree": DecisionTreeRegressor(),
                "Gradient Boosting": GradientBoostingRegressor(),
                "Linear Regression": LinearRegression(),
                "CatBoosting Regressor": CatBoostRegressor(verbose=False),
                "XGBRegressor": XGBRegressor(),
                "AdaBoost Regressor": AdaBoostRegressor(),
            }

            # Reduced parameter grids for speed
            params = {
                "Decision Tree": {
                    'criterion': ['squared_error', 'absolute_error'],
                    'max_depth': [5, 10]
                },
                "Random Forest": {
                    'n_estimators': [50, 100]
                },
                "Gradient Boosting": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [50, 100]
                },
                "Linear Regression": {},
                "XGBRegressor": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [50, 100]
                },
                "CatBoosting Regressor": {
                    'depth': [6, 8],
                    'learning_rate': [0.05, 0.1],
                    'iterations': [50, 100]
                },
                "AdaBoost Regressor": {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.05, 0.1]
                }
            }

            model_report, best_model = evaluate_models_regression(
                X_train=X_train, y_train=y_train,
                X_test=X_test, y_test=y_test,
                models=models, param=params
            )

            best_model_score = max(model_report.values())
            best_model_name = max(model_report, key=model_report.get)

            if best_model_score < 0.6:
                raise CustomException("No good regression model found")

            logging.info(f"Best regression model: {best_model_name} with R2 score: {best_model_score}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            r2_square = r2_score(y_test, predicted)
            return r2_square

        except Exception as e:
            raise CustomException(e, sys)

    # ------------------ CLASSIFICATION ------------------
    def initiate_model_trainer_classification(self, train_array, test_array):
        try:
            logging.info("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            models = {
                "Random Forest": RandomForestClassifier(),
                "Decision Tree": DecisionTreeClassifier(),
                "Gradient Boosting": GradientBoostingClassifier(),
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "CatBoost Classifier": CatBoostClassifier(verbose=False),
                "XGBoost Classifier": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
                "AdaBoost Classifier": AdaBoostClassifier(),
                "KNN Classifier": KNeighborsClassifier()
            }

            # Reduced parameter grids for speed
            params = {
                "Decision Tree": {
                    'criterion': ['gini', 'entropy'],
                    'max_depth': [5, 10]
                },
                "Random Forest": {
                    'n_estimators': [50, 100],
                    'max_depth': [5, 10]
                },
                "Gradient Boosting": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [50, 100]
                },
                "Logistic Regression": {
                    'C': [0.1, 1.0]
                },
                "CatBoost Classifier": {
                    'depth': [6, 8],
                    'learning_rate': [0.05, 0.1],
                    'iterations': [50, 100]
                },
                "XGBoost Classifier": {
                    'learning_rate': [0.05, 0.1],
                    'n_estimators': [50, 100]
                },
                "AdaBoost Classifier": {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.05, 0.1]
                },
                "KNN Classifier": {
                    'n_neighbors': [3, 5]
                }
            }

            model_report, best_model = evaluate_models_classification(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params
            )

            best_model_score = max(model_report.values())
            best_model_name = max(model_report, key=model_report.get)

            if best_model_score < 0.6:
                raise CustomException("No good classification model found")

            logging.info(f"Best classification model: {best_model_name} with F1 score: {best_model_score}")

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            y_pred = best_model.predict(X_test)
            final_accuracy = accuracy_score(y_test, y_pred)
            return final_accuracy

        except Exception as e:
            raise CustomException(e, sys)

    # ------------------ AUTO-DETECT ------------------
    def initiate_model_trainer_auto(self, train_array, test_array):
        try:
            logging.info("Auto-detecting problem type based on target variable...")

            y_train = train_array[:, -1]
            y_series = pd.Series(y_train)

            unique_count = len(np.unique(y_train))
            unique_ratio = unique_count / len(y_train)

            if (
                y_series.dtype == 'object'
                or (np.issubdtype(y_series.dtype, np.integer) and unique_count <= 20 and unique_ratio < 0.05)
            ):
                logging.info("Detected classification problem")
                return self.initiate_model_trainer_classification(train_array, test_array)
            else:
                logging.info("Detected regression problem")
                return self.initiate_model_trainer(train_array, test_array)

        except Exception as e:
            raise CustomException(e, sys)
