import os
import sys
import numpy as np 
import pandas as pd
import pickle
from sklearn.metrics import r2_score, f1_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
    except Exception as e:
        raise CustomException(e, sys)

# -------------------------
# Regression evaluation
# -------------------------
from sklearn.model_selection import GridSearchCV
import numpy as np

def evaluate_models_classification(X_train, y_train, X_test, y_test, models, param):
    """
    Returns: (model_report: dict[str,float], best_model_name: str, best_model: estimator)
    scoring: accuracy
    """
    model_report = {}
    best_model_name = None
    best_model = None
    best_score = -np.inf
    errors = {}

    for model_name, model in models.items():
        try:
            grid = param.get(model_name, {})
            # Allow empty grids
            if grid:
                gs = GridSearchCV(model, param_grid=grid, cv=3, scoring='accuracy', n_jobs=-1, error_score='raise')
                gs.fit(X_train, y_train)
                tuned_model = gs.best_estimator_
            else:
                tuned_model = model.fit(X_train, y_train)

            # evaluate
            y_pred = tuned_model.predict(X_test)
            from sklearn.metrics import accuracy_score
            score = accuracy_score(y_test, y_pred)

            model_report[model_name] = score
            if score > best_score:
                best_score = score
                best_model_name = model_name
                best_model = tuned_model
        except Exception as e:
            errors[model_name] = repr(e)

    if not model_report and errors:
        # Surface the first concrete error to help debugging
        first_model, first_err = next(iter(errors.items()))
        raise CustomException(f"All classification fits failed. Example [{first_model}] error: {first_err}", sys)

    return model_report, best_model_name, best_model


def evaluate_models_regression(X_train, y_train, X_test, y_test, models, param):
    """
    Returns: (model_report: dict[str,float], best_model_name: str, best_model: estimator)
    scoring: R^2
    """
    model_report = {}
    best_model_name = None
    best_model = None
    best_score = -np.inf
    errors = {}

    for model_name, model in models.items():
        try:
            grid = param.get(model_name, {})
            if grid:
                gs = GridSearchCV(model, param_grid=grid, cv=3, scoring='r2', n_jobs=-1, error_score='raise')
                gs.fit(X_train, y_train)
                tuned_model = gs.best_estimator_
            else:
                tuned_model = model.fit(X_train, y_train)

            # evaluate
            y_pred = tuned_model.predict(X_test)
            from sklearn.metrics import r2_score
            score = r2_score(y_test, y_pred)

            model_report[model_name] = score
            if score > best_score:
                best_score = score
                best_model_name = model_name
                best_model = tuned_model
        except Exception as e:
            errors[model_name] = repr(e)

    if not model_report and errors:
        first_model, first_err = next(iter(errors.items()))
        raise CustomException(f"All regression fits failed. Example [{first_model}] error: {first_err}", sys)

    return model_report, best_model_name, best_model
