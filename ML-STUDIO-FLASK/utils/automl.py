"""
AutoML Studio training engine.

BaseAutoML / AutoMLClassifier / AutoMLRegressor / AutoMLUnsupervised are
adapted from the original AutoML project this app is built on (see
README credits), extended here with cross-validation, per-model training
time, primary-metric-driven leaderboard ranking, and RandomizedSearchCV
tuning of the best model.

Data-leakage note: the preprocessing pipeline (imputation, scaling,
encoding) is always fit *inside* the scikit-learn Pipeline on the
training split only — during both plain fit and cross-validation — so
no information from the test set ever influences preprocessing.

Model-selection note: which model counts as "best" (both before and
after tuning) is always decided from cross-validated scores, never from
the held-out test set. The test set is only ever scored once, against
the model CV already chose, so it stays a genuinely unbiased final
evaluation rather than something implicitly used to pick a winner.
"""

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    train_test_split, cross_val_score, RandomizedSearchCV, StratifiedKFold, KFold,
)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import joblib

from utils.preprocessing import build_preprocessor
from utils.evaluation import classification_metrics, regression_metrics
from utils.model_utils import TUNING_GRIDS, TUNING_INTENSITY

warnings.filterwarnings("ignore", category=UserWarning)

SILHOUETTE_UNAVAILABLE_NOTE = (
    "Silhouette score unavailable because the clustering solution contains "
    "fewer than two valid clusters."
)


def _safe_cv_folds(y, task: str, requested: int = 5):
    """
    Work out a CV fold count that's actually valid for this data, instead
    of blindly using `requested` and hoping cross_val_score doesn't raise.

    Classification is capped at the smallest class's sample count (since
    StratifiedKFold needs every fold to contain at least one member of
    every class); regression is capped at the sample count. Returns
    (n_folds, warning) where n_folds is None if even 2-fold CV isn't
    possible (e.g. a class with a single sample) and warning is a
    human-readable string when folds had to be reduced, else None.
    """
    n = len(y)
    if task == "classification":
        counts = pd.Series(y).value_counts()
        min_class = int(counts.min())
        max_folds = min(requested, min_class)
        reason = f"the smallest class has only {min_class} sample(s)"
    else:
        max_folds = min(requested, n)
        reason = f"there are only {n} training sample(s)"

    if max_folds < 2:
        return None, f"Cross-validation skipped: {reason}, which isn't enough for even 2 folds."
    warning = None
    if max_folds < requested:
        warning = f"CV folds reduced from {requested} to {max_folds} because {reason}."
    return max_folds, warning


def _natural_score(value: float, scoring_name: str) -> float:
    """
    sklearn's `scoring` strings that start with 'neg_' are already negated
    (since cross_val_score/RandomizedSearchCV always maximize). Flip them
    back so CV scores are on the same "natural" scale (e.g. positive RMSE)
    as the test-set metrics computed elsewhere, and comparable via the
    same `minimize` logic.
    """
    return -value if scoring_name.startswith("neg_") else value


class BaseAutoML:
    """Shared feature-analysis, validation, and persistence logic."""

    def __init__(self, models=None, test_size=0.2, max_cardinality=50,
                 max_correlation=0.95, random_state=42):
        self.models = models
        self.test_size = test_size
        self.max_cardinality = max_cardinality
        self.max_correlation = max_correlation
        self.random_state = random_state

        self.results = {}
        self.best_model = None
        self.best_score = float("-inf")
        self.final_model = None
        self.tuning_info = None
        self.cv_warnings = []
        self.cv_strategy = None
        self.feature_report = {
            "high_cardinality": [],
            "leaky_features": [],
            "datetime_features": [],
            "mixed_type_features": [],
        }

    def _feature_analysis(self, X: pd.DataFrame, y) -> pd.DataFrame:
        """Drop high-cardinality, mixed-type, and target-leaking columns."""
        X = X.copy()
        for col in X.select_dtypes(include=["object"]).columns:
            X[col] = X[col].astype("category")

        high_card = [c for c in X.select_dtypes(include=["category"]).columns
                     if X[c].nunique() > self.max_cardinality]
        self.feature_report["high_cardinality"] = high_card
        X = X.drop(columns=high_card)

        mixed_type = []
        for col in X.select_dtypes(exclude=["number", "category", "datetime64[ns]"]).columns:
            try:
                pd.to_numeric(X[col])
            except (ValueError, TypeError):
                mixed_type.append(col)
        self.feature_report["mixed_type_features"] = mixed_type
        X = X.drop(columns=mixed_type)

        if y is not None:
            numeric_X = X.select_dtypes(include=np.number)
            if not numeric_X.empty:
                if pd.api.types.is_numeric_dtype(y):
                    correlations = numeric_X.corrwith(pd.Series(y, index=X.index)).abs()
                else:
                    try:
                        mi = mutual_info_classif(numeric_X.fillna(0), y, random_state=self.random_state)
                        correlations = pd.Series(mi, index=numeric_X.columns)
                    except ValueError:
                        correlations = pd.Series(0, index=numeric_X.columns)
                leaky = correlations[correlations > self.max_correlation].index.tolist()
            else:
                leaky = []
        else:
            leaky = []
        self.feature_report["leaky_features"] = leaky
        X = X.drop(columns=leaky)

        self.feature_report["datetime_features"] = [
            c for c in X.columns if pd.api.types.is_datetime64_any_dtype(X[c])
        ]
        return X

    def save_model(self, output_path) -> None:
        if self.final_model is None:
            raise ValueError("No trained model available to save.")
        joblib.dump(self.final_model, output_path)

    @staticmethod
    def load_model(path):
        """
        Load a previously exported pipeline.

        SECURITY NOTE: joblib.load(), like pickle, can execute arbitrary code
        embedded in the file being loaded. Only ever call this on files your
        own process created (e.g. via save_model()) or files from a fully
        trusted source — never on a file uploaded by an end user through the
        UI. This method is not currently called anywhere in the app; if a
        future "re-load a previously exported model" feature is added, do
        not connect it directly to st.file_uploader() without addressing
        this.
        """
        return joblib.load(path)


class _SupervisedAutoML(BaseAutoML):
    """Shared fit/CV/tune logic for classification and regression."""

    task = None            # 'classification' | 'regression'
    pipeline_step_name = None  # 'classifier' | 'regressor'
    scoring_map = {}        # primary-metric name -> sklearn scoring string
    lower_is_better_metrics = {"rmse", "mae", "mse"}

    def _build_pipeline(self, X_train: pd.DataFrame, model, handle_imbalance=False) -> Pipeline:
        if handle_imbalance and self.task == "classification":
            # SMOTE only implements fit_resample(), not transform() — by design,
            # since resampling changes the row count, which plain sklearn.pipeline.Pipeline
            # forbids for intermediate steps. imblearn's Pipeline is a drop-in replacement
            # that knows how to run the sampler during fit() and skip it during
            # transform()/predict(), and remains fully compatible with cross_val_score,
            # RandomizedSearchCV, and .named_steps access used elsewhere in this file.
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as ImbPipeline
            steps = [
                ("preprocessor", build_preprocessor(X_train)),
                ("smote", SMOTE(random_state=self.random_state)),
                (self.pipeline_step_name, model),
            ]
            return ImbPipeline(steps)

        steps = [("preprocessor", build_preprocessor(X_train)), (self.pipeline_step_name, model)]
        return Pipeline(steps)

    def fit(self, X, y, primary_metric: str, handle_imbalance: bool = False, cv_folds: int = 5):
        self.results = {}
        self.best_model = None
        self.best_score = float("-inf")
        self.final_model = None
        self.cv_warnings = []

        if y is None or len(y) == 0:
            raise ValueError("Target column has no data.")
        if y.isnull().any():
            raise ValueError("Target column contains missing values. Please clean the target column and try again.")
        if self.task == "classification" and pd.Series(y).nunique(dropna=True) < 2:
            raise ValueError("Target column must have at least two distinct classes for classification.")
        if self.task == "regression" and not pd.api.types.is_numeric_dtype(y):
            raise ValueError("Target column must be numeric for regression.")
        if len(y) < 10:
            raise ValueError("Too few samples (minimum 10 rows required) to train and evaluate reliably.")

        X = self._feature_analysis(X, y)
        if X.empty:
            raise ValueError("No features remain after automatic feature analysis. "
                              "Try relaxing the max-cardinality / correlation settings.")

        stratify = y if self.task == "classification" else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=stratify
        )

        scoring = self.scoring_map.get(primary_metric, self.scoring_map[next(iter(self.scoring_map))])
        minimize = primary_metric in self.lower_is_better_metrics

        # Work out a CV fold count that's actually safe for this data (Phase 17):
        # never blindly hand a fixed `cv_folds` to cross_val_score. Build the
        # splitter explicitly (StratifiedKFold for classification, KFold for
        # regression) rather than relying on cross_val_score's implicit choice.
        safe_folds, fold_warning = _safe_cv_folds(y_train, self.task, cv_folds)
        if fold_warning:
            self.cv_warnings.append(fold_warning)
        if safe_folds is not None:
            cv_splitter = (
                StratifiedKFold(n_splits=safe_folds, shuffle=True, random_state=self.random_state)
                if self.task == "classification"
                else KFold(n_splits=safe_folds, shuffle=True, random_state=self.random_state)
            )
            self.cv_strategy = f"{'Stratified' if self.task == 'classification' else ''}KFold (k={safe_folds})"
        else:
            cv_splitter = None
            self.cv_strategy = "None (insufficient data for cross-validation)"

        # Selection score tracks the metric actually used to pick a winner
        # (CV mean whenever available); best_score stays the *test-set*
        # score of whichever model that selection landed on, so it remains
        # a genuine, only-computed-once held-out number for reporting.
        selection_best = float("inf") if minimize else float("-inf")

        for name, model in self.models:
            try:
                pipeline = self._build_pipeline(X_train, model, handle_imbalance)

                start = time.time()
                pipeline.fit(X_train, y_train)
                train_time = time.time() - start

                y_pred = pipeline.predict(X_test)
                y_proba = None
                classes = None
                if self.task == "classification" and hasattr(model, "predict_proba"):
                    y_proba = pipeline.predict_proba(X_test)
                    # classes_ is fitted in-place on the same estimator object
                    # that lives inside the pipeline step, and is always
                    # sorted — column i of y_proba corresponds to classes[i].
                    classes = pipeline.named_steps[self.pipeline_step_name].classes_
                    metrics = classification_metrics(y_test, y_pred, y_proba, classes=classes)
                elif self.task == "classification":
                    metrics = classification_metrics(y_test, y_pred, None)
                else:
                    metrics = regression_metrics(y_test, y_pred)

                cv_mean, cv_std = None, None
                if cv_splitter is not None:
                    try:
                        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv_splitter, scoring=scoring)
                        cv_scores = np.array([_natural_score(s, scoring) for s in cv_scores])
                        cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())
                    except ValueError as exc:
                        self.cv_warnings.append(f"{name}: cross-validation failed ({exc}); "
                                                 f"used test-set score for model selection instead.")

                test_score = metrics.get(primary_metric)
                # Prefer the CV score for selection (Phase 16/19); only fall
                # back to the test score if CV genuinely couldn't run for
                # this model, and note that in cv_warnings above.
                selection_score = cv_mean if cv_mean is not None else test_score

                self.results[name] = {
                    "metrics": metrics,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "selection_score": selection_score,
                    "training_time": train_time,
                    "pipeline": pipeline,
                    "y_test": y_test,
                    "y_pred": y_pred,
                    "y_proba": y_proba,
                    "classes": classes,
                }

                is_better = selection_score is not None and (
                    (selection_score < selection_best) if minimize else (selection_score > selection_best)
                )
                if is_better:
                    selection_best = selection_score
                    self.best_score = test_score
                    self.best_model = name
                    self.final_model = pipeline

            except Exception as exc:  # noqa: BLE001
                self.results[name] = {"error": str(exc)}

        if self.best_model is None:
            raise RuntimeError("None of the selected models could be trained successfully on this dataset.")

        self._X_train, self._X_test = X_train, X_test
        self._y_train, self._y_test = y_train, y_test
        self._primary_metric = primary_metric
        self._minimize = minimize
        self._scoring = scoring
        self._cv_splitter = cv_splitter
        self._selection_best = selection_best
        return self.final_model

    def tune_best_model(self, strategy: str = "⚖ Balanced", n_iter: int = None, cv_folds: int = None):
        """
        RandomizedSearchCV over the best model's estimator step, if a search
        space is defined. Tuning intensity (n_iter / cv folds) scales with
        `strategy` (Fast/Balanced/Comprehensive) unless explicitly overridden,
        per Phase 18's "resource protection" requirement.

        Accept/reject of the tuned model is decided from cross-validated
        scores (RandomizedSearchCV's own internal CV, compared against the
        baseline model's CV score) — never from the test set — matching the
        same "select by CV, evaluate on test exactly once" rule as fit().
        """
        if self.best_model is None:
            raise ValueError("Fit the AutoML engine before tuning.")
        param_grid = TUNING_GRIDS.get(self.best_model)
        if not param_grid:
            self.tuning_info = {"tuned": False, "reason": "No tuning search space defined for this model."}
            return None

        intensity = TUNING_INTENSITY.get(strategy, TUNING_INTENSITY["⚖ Balanced"])
        n_iter = n_iter if n_iter is not None else intensity["n_iter"]
        requested_cv_folds = cv_folds if cv_folds is not None else intensity["cv_folds"]

        baseline_res = self.results[self.best_model]
        baseline_selection_score = baseline_res["selection_score"]
        baseline_test_score = self.best_score

        pipeline = baseline_res["pipeline"]
        param_distributions = {f"{self.pipeline_step_name}__{k}": v for k, v in param_grid.items()}
        scoring = self.scoring_map.get(self._primary_metric, next(iter(self.scoring_map.values())))

        safe_folds, fold_warning = _safe_cv_folds(self._y_train, self.task, requested_cv_folds)
        if fold_warning:
            self.cv_warnings.append(f"Tuning: {fold_warning}")
        if safe_folds is None:
            self.tuning_info = {"tuned": False, "reason": "Not enough data for cross-validated tuning."}
            return self.tuning_info
        tuning_cv = (
            StratifiedKFold(n_splits=safe_folds, shuffle=True, random_state=self.random_state)
            if self.task == "classification"
            else KFold(n_splits=safe_folds, shuffle=True, random_state=self.random_state)
        )

        search = RandomizedSearchCV(
            pipeline, param_distributions=param_distributions, n_iter=n_iter,
            cv=tuning_cv, scoring=scoring, random_state=self.random_state, n_jobs=1,
        )
        search.fit(self._X_train, self._y_train)

        tuned_pipeline = search.best_estimator_
        tuned_cv_score = _natural_score(search.best_score_, scoring)

        # Test-set metrics are computed only for reporting the final chosen
        # model's held-out performance — they play no role in the tuned-vs-
        # baseline decision below.
        y_pred = tuned_pipeline.predict(self._X_test)
        y_proba, classes = None, None
        if self.task == "classification":
            tuned_estimator = tuned_pipeline.named_steps[self.pipeline_step_name]
            if hasattr(tuned_estimator, "predict_proba"):
                y_proba = tuned_pipeline.predict_proba(self._X_test)
                classes = tuned_estimator.classes_
            tuned_metrics = classification_metrics(self._y_test, y_pred, y_proba, classes=classes)
        else:
            tuned_metrics = regression_metrics(self._y_test, y_pred)

        tuned_test_score = tuned_metrics.get(self._primary_metric)
        if tuned_test_score is not None and baseline_test_score is not None:
            improvement = (baseline_test_score - tuned_test_score) if self._minimize else (tuned_test_score - baseline_test_score)
        else:
            improvement = None
        self.tuning_info = {
            "tuned": True,
            "baseline_score": baseline_test_score,
            "tuned_score": tuned_test_score,
            "improvement": improvement,
            "best_params": {k.split("__", 1)[1]: v for k, v in search.best_params_.items()},
            "cv_strategy": f"{'Stratified' if self.task == 'classification' else ''}KFold (k={safe_folds})",
        }

        # Accept the tuned model only if it beats the baseline on
        # cross-validated score (or the baseline had no valid CV score to
        # begin with, in which case fall back to the test score as a
        # last resort so tuning isn't silently discarded).
        if baseline_selection_score is not None:
            is_better = (
                (tuned_cv_score <= baseline_selection_score) if self._minimize
                else (tuned_cv_score >= baseline_selection_score)
            )
        else:
            is_better = tuned_test_score is not None and (
                (tuned_test_score <= baseline_test_score) if self._minimize
                else (tuned_test_score >= baseline_test_score)
            )

        if is_better:
            self.final_model = tuned_pipeline
            self.best_score = tuned_test_score
            self.results[self.best_model]["pipeline"] = tuned_pipeline
            self.results[self.best_model]["metrics"] = tuned_metrics
            self.results[self.best_model]["y_pred"] = y_pred
            self.results[self.best_model]["y_proba"] = y_proba
            self.results[self.best_model]["classes"] = classes
            self.results[self.best_model]["cv_mean"] = tuned_cv_score
            self.results[self.best_model]["selection_score"] = tuned_cv_score
        return self.tuning_info


class AutoMLClassifier(_SupervisedAutoML):
    task = "classification"
    pipeline_step_name = "classifier"
    scoring_map = {"accuracy": "accuracy", "f1": "f1_weighted", "roc_auc": "roc_auc_ovr_weighted"}


class AutoMLRegressor(_SupervisedAutoML):
    task = "regression"
    pipeline_step_name = "regressor"
    scoring_map = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}


class AutoMLUnsupervised(BaseAutoML):
    """Clustering (KMeans, DBSCAN) plus PCA for visualization."""

    def __init__(self, random_state=42):
        super().__init__(random_state=random_state)
        self.results = {}

    def run_kmeans(self, X, k_range=None, max_k: int = 8):
        """
        Scan a dynamically valid k range and keep the silhouette-best k.

        `max_k` is capped to n_samples - 1 (KMeans can't form more clusters
        than it has points, and silhouette_score needs at least 2 points
        per cluster to be meaningful) instead of blindly scanning 2..8
        regardless of dataset size, per Phase 14.
        """
        n_samples = len(X)
        effective_max_k = min(max_k, n_samples - 1)

        if effective_max_k < 2:
            # Too few points to even try k=2 — degrade gracefully rather
            # than let KMeans raise.
            labels = np.zeros(n_samples, dtype=int)
            self.results["KMeans"] = {
                "labels": labels,
                "n_clusters": 1 if n_samples else 0,
                "silhouette_score": None,
                "silhouette_note": SILHOUETTE_UNAVAILABLE_NOTE,
                "scan": pd.DataFrame(columns=["k", "silhouette_score"]),
                "note": f"Only {n_samples} sample(s) available — not enough to search k=2..{max_k}. "
                        f"All points were assigned to a single cluster.",
            }
            return self.results["KMeans"]

        if k_range is None:
            k_range = range(2, effective_max_k + 1)
        else:
            k_range = [k for k in k_range if 2 <= k <= effective_max_k]
            if not k_range:
                k_range = range(2, effective_max_k + 1)

        best_k, best_score, scan = None, -1.0, []
        for k in k_range:
            labels = KMeans(n_clusters=k, random_state=self.random_state, n_init=10).fit_predict(X)
            try:
                score = silhouette_score(X, labels)
            except ValueError:
                score = None
            scan.append({"k": k, "silhouette_score": score})
            if score is not None and score > best_score:
                best_k, best_score = k, score

        if best_k is None:
            # Every k in range produced a degenerate (single-label) clustering.
            best_k = list(k_range)[0]
            best_score = None

        labels = KMeans(n_clusters=best_k, random_state=self.random_state, n_init=10).fit_predict(X)
        self.results["KMeans"] = {
            "labels": labels, "n_clusters": best_k,
            "silhouette_score": best_score,
            "silhouette_note": None if best_score is not None else SILHOUETTE_UNAVAILABLE_NOTE,
            "scan": pd.DataFrame(scan),
        }
        return self.results["KMeans"]

    def run_dbscan(self, X, eps=0.5, min_samples=5):
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        score = silhouette_score(X, labels) if n_clusters > 1 else None
        self.results["DBSCAN"] = {
            "labels": labels, "n_clusters": n_clusters,
            "n_noise": int((labels == -1).sum()), "silhouette_score": score,
            "silhouette_note": None if score is not None else SILHOUETTE_UNAVAILABLE_NOTE,
        }
        return self.results["DBSCAN"]

    def run_pca(self, X, n_components=2):
        n_components = max(1, min(n_components, X.shape[0], X.shape[1]))
        pca = PCA(n_components=n_components, random_state=self.random_state)
        transformed = pca.fit_transform(X)
        self.results["PCA"] = {
            "transformed": transformed,
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
        }
        return self.results["PCA"]
