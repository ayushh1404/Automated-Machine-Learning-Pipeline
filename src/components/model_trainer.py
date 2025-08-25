import os
import sys
from dataclasses import dataclass
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder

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
from src.utils import save_object, evaluate_models_classification, evaluate_models_regression


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")
    rf_model_file_path: str = os.path.join('artifacts', 'rf_model.pkl')


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    # ---------- helpers ----------
    @staticmethod
    def _analyze_target(y: np.ndarray):
        """
        Analyze target to decide task type.

        Returns:
          is_classification (bool),
          num_unique (int),
          unique_ratio (float),
          is_numeric (bool),
          is_int_like (bool)
        """
        y_series = pd.Series(y).dropna()
        n = len(y_series)
        uniques = pd.unique(y_series)
        num_unique = len(uniques)
        unique_ratio = (num_unique / n) if n else 1.0

        is_numeric = pd.api.types.is_numeric_dtype(y_series)
        is_int_like = False
        if is_numeric and n:
            vals = y_series.to_numpy()
            is_int_like = np.allclose(vals, np.round(vals), rtol=0, atol=1e-9)

        # classification if: non-numeric OR binary OR few integer-like classes
        is_classification = (
            (not is_numeric)
            or (num_unique == 2)
            or (is_int_like and num_unique <= 20 and unique_ratio < 0.1)
        )

        return is_classification, num_unique, unique_ratio, is_numeric, is_int_like

    # ---------------------- REGRESSION ----------------------
    def initiate_model_trainer(self, train_array, test_array, return_report=False):
        """Regression training"""
        try:
            logging.info("Split training and test input data (regression)")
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

            params = {
                "Decision Tree": {'criterion': ['squared_error', 'friedman_mse']},
                "Random Forest": {'n_estimators': [32, 64]},
                "Gradient Boosting": {
                    'learning_rate': [0.1, 0.05],
                    'subsample': [0.8, 0.9],
                    'n_estimators': [32, 64]
                },
                "Linear Regression": {},
                "XGBRegressor": {
                    'learning_rate': [0.1, 0.05],
                    'n_estimators': [32, 64]
                },
                "CatBoosting Regressor": {
                    'depth': [6, 8],
                    'learning_rate': [0.05, 0.1],
                    'iterations': [50, 100]
                },
                "AdaBoost Regressor": {
                    'learning_rate': [0.1, 0.5],
                    'n_estimators': [32, 64]
                }
            }

            model_report, best_model_name, best_model = evaluate_models_regression(
                X_train, y_train, X_test, y_test, models, params
            )

            best_model_score = max(model_report.values())
            if best_model_score < 0.6:
                raise CustomException("No best model found", sys)

            logging.info(f"Best regression model: {best_model_name}")
            save_object(self.model_trainer_config.trained_model_file_path, best_model)

            # optional quick RF model for feature importance etc.
            try:
                rf_reg = RandomForestRegressor()
                rf_reg.fit(X_train, y_train)
                save_object(self.model_trainer_config.rf_model_file_path, rf_reg)
            except Exception as e:
                logging.warning(f"Could not save Random Forest Regressor: {e}")

            r2_square = r2_score(y_test, best_model.predict(X_test))
            return (r2_square, best_model_name, model_report) if return_report else r2_square

        except Exception as e:
            raise CustomException(e, sys)

    # ---------------------- CLASSIFICATION ----------------------
    def initiate_model_trainer_classification(self, train_array, test_array, return_report=False):
        """Classification training. Assumes target is already integer-coded. Still guards it."""
        try:
            logging.info("Split training and test input data (classification)")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1],
            )

            # FINAL GUARD: ensure ints for classifiers
            if not pd.api.types.is_integer_dtype(y_train):
                # encode everything deterministically
                le = LabelEncoder()
                y_train = le.fit_transform(y_train.astype(str))
                y_test = le.transform(y_test.astype(str))

            models = {
                "Random Forest": RandomForestClassifier(),
                "Decision Tree": DecisionTreeClassifier(),
                "Gradient Boosting": GradientBoostingClassifier(),
                "Logistic Regression": LogisticRegression(max_iter=1000),
                "CatBoost Classifier": CatBoostClassifier(verbose=False),
                "XGBoost Classifier": XGBClassifier(eval_metric='logloss'),
                "AdaBoost Classifier": AdaBoostClassifier(),
                "KNN Classifier": KNeighborsClassifier()
            }

            params = {
                "Decision Tree": {
                    'criterion': ['gini', 'entropy'],
                    'max_depth': [3, 5, 10, 15]
                },
                "Random Forest": {
                    'n_estimators': [50, 100, 150],
                    'max_depth': [3, 5, 10]
                },
                "Gradient Boosting": {
                    'learning_rate': [0.01, 0.1, 0.2],
                    'n_estimators': [50, 100, 150]
                },
                "Logistic Regression": {'C': [0.1, 1.0, 10.0]},
                "CatBoost Classifier": {
                    'depth': [4, 6, 8],
                    'learning_rate': [0.01, 0.05, 0.1],
                    'iterations': [50, 100]
                },
                "XGBoost Classifier": {
                    'learning_rate': [0.01, 0.1],
                    'n_estimators': [50, 100]
                },
                "AdaBoost Classifier": {
                    'n_estimators': [50, 100],
                    'learning_rate': [0.01, 0.1, 1.0]
                },
                "KNN Classifier": {'n_neighbors': [3, 5, 7]}
            }

            model_report, best_model_name, best_model = evaluate_models_classification(
                X_train, y_train, X_test, y_test, models, params
            )

            best_model_score = max(model_report.values())
            if best_model_score < 0.6:
                raise CustomException("No good classification model found", sys)

            logging.info(f"Best classification model: {best_model_name}")
            save_object(self.model_trainer_config.trained_model_file_path, best_model)

            # optional quick RF model
            try:
                rf_clf = RandomForestClassifier()
                rf_clf.fit(X_train, y_train)
                save_object(self.model_trainer_config.rf_model_file_path, rf_clf)
            except Exception as e:
                logging.warning(f"Could not save Random Forest Classifier: {e}")

            final_accuracy = accuracy_score(y_test, best_model.predict(X_test))
            return (final_accuracy, best_model_name, model_report) if return_report else final_accuracy

        except Exception as e:
            raise CustomException(e, sys)

    # ---------------------- AUTO DETECTION ----------------------
    def initiate_model_trainer_auto(self, train_array, test_array, target_column, original_df, return_report=True):
        """
        Auto-detect classification vs regression.
        Always integer-encode classification targets BEFORE calling the classifier.
        """
        try:
            logging.info("Auto-detecting problem type...")

            X_train, y_train = train_array[:, :-1], train_array[:, -1]
            X_test, y_test = test_array[:, :-1], test_array[:, -1]

            # Detect using raw target (from transformation)
            is_clf, num_unique, uniq_ratio, is_numeric, is_int_like = self._analyze_target(y_train)
            logging.info(
                f"Target analysis -> is_clf={is_clf} | num_unique={num_unique} | "
                f"unique_ratio={uniq_ratio:.4f} | is_numeric={is_numeric} | is_int_like={is_int_like}"
            )

            if is_clf:
                # FORCE integer coding for all classification cases
                le = LabelEncoder()
                y_train_enc = le.fit_transform(y_train.astype(str))
                y_test_enc = le.transform(y_test.astype(str))

                train_cls = np.column_stack([X_train, y_train_enc])
                test_cls = np.column_stack([X_test, y_test_enc])

                score, best_model_name, model_report = self.initiate_model_trainer_classification(
                    train_cls, test_cls, return_report=True
                )
            else:
                train_reg = np.column_stack([X_train, y_train])
                test_reg = np.column_stack([X_test, y_test])

                score, best_model_name, model_report = self.initiate_model_trainer(
                    train_reg, test_reg, return_report=True
                )

            return (score, best_model_name, model_report) if return_report else score

        except Exception as e:
            raise CustomException(e, sys)
