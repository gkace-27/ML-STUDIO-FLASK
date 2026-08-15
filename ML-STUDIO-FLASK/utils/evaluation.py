"""
Evaluation metrics and lightweight HTML report generation for AutoML Studio.
"""

from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    r2_score, mean_absolute_error, mean_squared_error,
)


def classification_metrics(y_test, y_pred, y_proba=None, classes=None) -> dict:
    """
    Compute the standard classification metric set; ROC-AUC is skipped safely
    if it can't be computed.

    ``classes`` should be the fitted classifier's ``classes_`` array. It is
    used to work out which column of ``y_proba`` (predict_proba output)
    corresponds to the "positive" class, so this works for ANY binary label
    encoding — 'No'/'Yes', 0/1, False/True, 'Negative'/'Positive', 'A'/'B',
    etc. scikit-learn always sorts ``classes_`` and puts column 1 of
    ``predict_proba`` next to ``classes_[1]``, so that's treated as the
    positive class here — the same convention ``predict_proba``, ``roc_curve``,
    and the rest of the app now use consistently.
    """
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "roc_auc": None,
    }
    if y_proba is not None:
        try:
            n_classes = y_proba.shape[1]
            if n_classes == 2:
                # roc_auc_score has no pos_label argument, so binarize y_true
                # ourselves against the same positive class predict_proba()
                # column 1 already represents. This avoids the ValueError
                # sklearn raises for non-{0,1}/{-1,1} string labels.
                pos_label = classes[1] if classes is not None else sorted(pd.unique(pd.Series(y_test)))[-1]
                y_true_bin = (np.asarray(y_test) == pos_label).astype(int)
                metrics["roc_auc"] = roc_auc_score(y_true_bin, y_proba[:, 1])
            else:
                metrics["roc_auc"] = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
        except (ValueError, IndexError):
            metrics["roc_auc"] = None
    return metrics


def get_roc_curve_data(y_test, y_proba, classes) -> dict | None:
    """
    Compute ROC-curve data for binary OR multiclass targets with ANY label
    encoding (strings, bools, ints...) — never raises.

    Returns:
      Binary:      {"type": "binary", "pos_label": ..., "fpr": arr, "tpr": arr, "auc": float}
      Multiclass:  {"type": "multiclass", "curves": [{"class": c, "fpr": arr, "tpr": arr, "auc": float}, ...]}
      None if curves cannot be computed (e.g. no probabilities, or a class
      that never appears in the test split).
    """
    from sklearn.metrics import roc_curve, auc as auc_score
    from sklearn.preprocessing import label_binarize

    if y_proba is None or classes is None:
        return None

    y_test = np.asarray(y_test)
    classes = np.asarray(classes)
    n_classes = len(classes)

    try:
        if n_classes == 2:
            # classes_ is sorted by sklearn, and predict_proba's column 1
            # always lines up with classes_[1] — this is what makes it the
            # "positive" class for roc_curve() no matter how it's labeled.
            pos_label = classes[1]
            fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1], pos_label=pos_label)
            return {"type": "binary", "pos_label": pos_label, "fpr": fpr, "tpr": tpr, "auc": auc_score(fpr, tpr)}
        elif n_classes > 2:
            y_bin = label_binarize(y_test, classes=classes)
            curves = []
            for i, cls in enumerate(classes):
                if y_bin[:, i].sum() == 0:
                    continue  # class absent from the test split — ROC undefined for it
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
                curves.append({"class": cls, "fpr": fpr, "tpr": tpr, "auc": auc_score(fpr, tpr)})
            return {"type": "multiclass", "curves": curves} if curves else None
        return None
    except (ValueError, IndexError):
        return None


def regression_metrics(y_test, y_pred) -> dict:
    """Compute R², MAE, MSE, RMSE, and MAPE (MAPE only when y_test has no zeros)."""
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    mse = mean_squared_error(y_test, y_pred)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mape": None,
    }
    if np.all(y_test != 0):
        metrics["mape"] = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100)
    return metrics


def get_feature_importance(pipeline, model_step_name: str, top_n: int = 10,
                            X_test=None, y_test=None, scoring: str | None = None,
                            random_state: int = 42) -> tuple[pd.DataFrame | None, str | None]:
    """
    Return (DataFrame, method) of the top-N most important features, using
    whatever explanation the model actually supports, in order of
    preference:

    1. Tree-based impurity importance (`feature_importances_`) — Decision
       Tree, Random Forest, Gradient Boosting, Extra Trees.
    2. Linear coefficient magnitude (`coef_`) — Logistic Regression, Ridge,
       Lasso, Linear Regression.
    3. Model-agnostic permutation importance (requires X_test/y_test) —
       covers everything else where the model exposes neither of the
       above: SVM, KNN, Naive Bayes, HistGradientBoosting, etc. Per
       Phase 20, this is the fallback "where practical" rather than
       mandatory, since it needs a held-out set and repeated scoring.

    Returns (None, None) when no importance could be computed at all.
    """
    model = pipeline.named_steps.get(model_step_name)
    if model is None:
        return None, None

    try:
        feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())
    except Exception:  # noqa: BLE001
        feature_names = None

    method = None
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
        method = "Built-in feature importance (impurity-based)"
    elif hasattr(model, "coef_"):
        importances = np.abs(np.ravel(model.coef_))
        method = "Coefficient magnitude (linear model)"
    elif X_test is not None and y_test is not None:
        try:
            from sklearn.inspection import permutation_importance
            result = permutation_importance(
                pipeline, X_test, y_test, n_repeats=5,
                random_state=random_state, scoring=scoring,
            )
            importances = result.importances_mean
            # Permutation importance is computed on the *raw* (pre-preprocessing)
            # feature columns, since it works by shuffling pipeline inputs —
            # not the expanded one-hot/encoded names from get_feature_names_out().
            feature_names = list(X_test.columns)
            method = "Permutation importance (model-agnostic)"
        except Exception:  # noqa: BLE001
            return None, None

    if importances is None:
        return None, None
    if not feature_names or len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).head(top_n)
    return df, method


def generate_html_report(context: dict) -> str:
    """
    Build a self-contained, dependency-free HTML report from a context
    dict. Expected keys (all optional): title, task, target, problem_type,
    dataset_summary (dict), leaderboard (DataFrame), best_model (str),
    best_metrics (dict), cv (dict), tuning (dict), feature_importance (DataFrame).
    """
    title = context.get("title", "AutoML Studio Report")
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    def _table(df: pd.DataFrame | None) -> str:
        if df is None or (hasattr(df, "empty") and df.empty):
            return "<p><em>Not available.</em></p>"
        return df.to_html(index=False, border=0, classes="report-table")

    def _kv_table(d: dict | None) -> str:
        if not d:
            return "<p><em>Not available.</em></p>"
        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in d.items())
        return f'<table class="report-table"><tbody>{rows}</tbody></table>'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; background:#0b1220; color:#e6ecf5; margin:0; padding:32px; }}
  .container {{ max-width: 900px; margin: 0 auto; }}
  h1 {{ color:#4da3ff; }}
  h2 {{ color:#9fc6ff; border-bottom: 1px solid #223047; padding-bottom:6px; margin-top:32px; }}
  .meta {{ color:#8ea0bd; font-size:14px; margin-bottom:24px;}}
  .report-table {{ border-collapse: collapse; width:100%; margin-top:8px; }}
  .report-table td, .report-table th {{ border:1px solid #223047; padding:8px 12px; text-align:left; font-size:14px;}}
  .report-table th {{ background:#152238; }}
  .card {{ background:#111b2e; border:1px solid #223047; border-radius:10px; padding:16px 20px; margin-top:12px;}}
  footer {{ margin-top:40px; color:#5c6c85; font-size:12px; }}
</style>
</head>
<body>
<div class="container">
  <h1>🚀 {title}</h1>
  <div class="meta">Generated {generated} &middot; Task: {context.get('task', '-')} &middot; Target: {context.get('target', '-')} &middot; Problem type: {context.get('problem_type', '-')}</div>

  <h2>Dataset Overview</h2>
  {_kv_table(context.get('dataset_summary'))}

  <h2>Model Leaderboard</h2>
  {_table(context.get('leaderboard'))}

  <h2>Best Model</h2>
  <div class="card">
    <strong>{context.get('best_model', '-')}</strong>
    {_kv_table(context.get('best_metrics'))}
  </div>

  <h2>Cross-Validation</h2>
  {_kv_table(context.get('cv'))}

  <h2>Hyperparameter Tuning</h2>
  {_kv_table(context.get('tuning'))}

  <h2>Feature Importance</h2>
  {_table(context.get('feature_importance'))}

  <footer>AutoML Studio | Automated Machine Learning Platform</footer>
</div>
</body>
</html>"""
    return html


def generate_model_card(context: dict) -> str:
    """
    Build a Markdown Model Card (Phase 23) — a compact, portable summary of
    what was trained, how the winning model was chosen and validated, and
    its known limitations. Complements generate_html_report() rather than
    replacing it.

    Expected keys (all optional): title, problem_type, dataset_shape,
    target, features (list), preprocessing, model, cv_strategy, cv_score,
    hyperparameters (dict), test_metrics (dict), limitations (list),
    warnings (list).
    """
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")
    features = context.get("features") or []
    hyperparameters = context.get("hyperparameters") or {}
    test_metrics = context.get("test_metrics") or {}
    limitations = context.get("limitations") or [
        "Trained on a single dataset snapshot; performance may not generalize to data "
        "with a materially different distribution.",
        "Automatic feature selection (high-cardinality / leakage / mixed-type removal) "
        "may have dropped columns that a domain expert would have kept.",
    ]
    warning_lines = context.get("warnings") or []

    lines = [
        f"# Model Card — {context.get('title', 'AutoML Studio Model')}",
        "",
        f"**Generated:** {generated}",
        "",
        "## Overview",
        f"- **Problem type:** {context.get('problem_type', '-')}",
        f"- **Dataset shape:** {context.get('dataset_shape', '-')}",
        f"- **Target column:** {context.get('target', '-')}",
        f"- **Features used ({len(features)}):** {', '.join(map(str, features)) if features else '-'}",
        f"- **Preprocessing:** {context.get('preprocessing', '-')}",
        "",
        "## Model Selection",
        f"- **Selected model:** {context.get('model', '-')}",
        "- **Selection method:** chosen by cross-validated score; the test set was "
        "evaluated exactly once, afterward, and played no role in choosing the model.",
        f"- **Cross-validation strategy:** {context.get('cv_strategy', '-')}",
        f"- **CV score ({context.get('primary_metric', 'primary metric')}):** {context.get('cv_score', '-')}",
        f"- **Hyperparameters:** {hyperparameters if hyperparameters else 'default (not tuned)'}",
        "",
        "## Held-Out Test Performance",
    ]
    if test_metrics:
        for k, v in test_metrics.items():
            lines.append(f"- **{k}:** {v}")
    else:
        lines.append("- Not available.")
    lines += ["", "## Limitations"]
    lines += [f"- {note}" for note in limitations]
    if warning_lines:
        lines += ["", "## Warnings Raised During Training"]
        lines += [f"- ⚠ {w}" for w in warning_lines]
    lines += [
        "",
        "---",
        "*Feature importance indicates how strongly features contributed to model "
        "predictions; it does not prove causality.*",
    ]
    return "\n".join(lines)
