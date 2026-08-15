"""
Centralized model registry for AutoML Studio.

Every model used anywhere in the app is defined exactly once here, along
with the model-selection "strategy" presets and the hyperparameter search
spaces used for tuning. Pages and the AutoML engine both import from this
module instead of redefining model lists.
"""

from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB


def classification_models(random_state: int = 42) -> dict:
    """Return {name: fitted-ready estimator} for every supported classifier."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state, n_estimators=200),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
        "Extra Trees": ExtraTreesClassifier(random_state=random_state, n_estimators=200),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=random_state),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(probability=True, random_state=random_state),
        "Naive Bayes": GaussianNB(),
    }


def regression_models(random_state: int = 42) -> dict:
    """Return {name: fitted-ready estimator} for every supported regressor."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(random_state=random_state),
        "Lasso": Lasso(random_state=random_state),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "Random Forest": RandomForestRegressor(random_state=random_state, n_estimators=200),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
        "Extra Trees": ExtraTreesRegressor(random_state=random_state, n_estimators=200),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=random_state),
    }


# Model-strategy presets shown in the sidebar. Names must match the keys
# returned by classification_models() / regression_models().
STRATEGIES = {
    "classification": {
        "⚡ Fast": ["Logistic Regression", "Decision Tree", "Random Forest"],
        "⚖ Balanced": ["Logistic Regression", "Decision Tree", "Random Forest",
                        "Gradient Boosting", "KNN"],
        "🚀 Comprehensive": list(classification_models().keys()),
    },
    "regression": {
        "⚡ Fast": ["Linear Regression", "Decision Tree", "Random Forest"],
        "⚖ Balanced": ["Linear Regression", "Ridge", "Decision Tree",
                        "Random Forest", "Gradient Boosting"],
        "🚀 Comprehensive": list(regression_models().keys()),
    },
}

# Compact RandomizedSearchCV search spaces. Only models likely to benefit
# from tuning (and that tune quickly) get an entry; others are skipped
# gracefully by the AutoML engine.
TUNING_GRIDS = {
    "Random Forest": {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 4, 6, 10],
        "min_samples_leaf": [1, 2, 4],
    },
    "Gradient Boosting": {
        "n_estimators": [100, 150, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [2, 3, 4, 5],
        "subsample": [0.7, 0.85, 1.0],
    },
    "Decision Tree": {
        "max_depth": [None, 3, 5, 8, 12, 20],
        "min_samples_split": [2, 4, 6, 10],
        "min_samples_leaf": [1, 2, 4, 8],
    },
    "Logistic Regression": {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "solver": ["lbfgs", "liblinear"],
    },
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11, 15],
        "weights": ["uniform", "distance"],
    },
    "Ridge": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "Lasso": {
        "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "Extra Trees": {
        "n_estimators": [100, 200, 300, 400],
        "max_depth": [None, 5, 10, 15, 20],
        "min_samples_split": [2, 4, 6, 10],
        "min_samples_leaf": [1, 2, 4],
    },
}

# Tuning intensity per model-selection strategy (Phase 18): how many
# RandomizedSearchCV iterations and CV folds to spend on the best model.
# Kept deliberately modest so tuning stays cheap enough for Streamlit
# Cloud's shared resources, scaling up only when the user opts into
# "Comprehensive".
TUNING_INTENSITY = {
    "⚡ Fast": {"n_iter": 8, "cv_folds": 3},
    "⚖ Balanced": {"n_iter": 15, "cv_folds": 3},
    "🚀 Comprehensive": {"n_iter": 25, "cv_folds": 5},
}


def get_models_for_strategy(task: str, strategy: str, random_state: int = 42,
                             selected_names: list | None = None) -> list:
    """
    Build the list of (name, estimator) tuples for training.

    If selected_names is given it overrides the strategy preset (used when
    a user manually checks/unchecks individual models).
    """
    registry = classification_models(random_state) if task == "classification" else regression_models(random_state)
    names = selected_names if selected_names is not None else STRATEGIES[task][strategy]
    return [(name, registry[name]) for name in names if name in registry]
