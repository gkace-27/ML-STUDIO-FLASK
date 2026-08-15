"""
AutoML Studio — Flask edition.

Same AutoML engine as the original Streamlit app (utils/ is reused
unchanged). Only the UI layer is different: plain HTML forms + Jinja
templates instead of Streamlit widgets, and matplotlib PNGs instead of
Plotly charts, so the whole thing stays small and easy to explain in a
viva.

State note: trained models are kept in a simple in-memory dict (SESSIONS)
keyed by a per-browser-session id. That's fine for a single-user college
demo running on one process; it is NOT how you'd persist state in a real
multi-user production app.
"""
import io
import json
import base64
import uuid
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, session, send_file, redirect, url_for

from utils.preprocessing import load_dataset, DatasetError, remove_duplicate_rows, drop_columns, build_preprocessor
from utils.feature_engineering import engineer_datetime_features
from utils import profiler
from utils.model_utils import STRATEGIES, get_models_for_strategy, classification_models, regression_models
from utils.automl import AutoMLClassifier, AutoMLRegressor, AutoMLUnsupervised
from utils.evaluation import get_feature_importance, generate_html_report, generate_model_card, get_roc_curve_data

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "college-project-secret-key")

SESSIONS = {}  # sid -> dict of per-user state (df, automl object, etc.)


def state():
    """Get (creating if needed) this browser session's server-side state dict."""
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return SESSIONS.setdefault(session["sid"], {})


def fig_to_b64(fig):
    """Render a matplotlib figure to a base64 PNG string for <img> tags."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="#111b2e")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def read_upload(file_storage):
    """Adapt a Flask upload (has .filename) to what load_dataset() expects (has .name)."""
    buf = io.BytesIO(file_storage.read())
    buf.name = file_storage.filename
    return load_dataset(buf)


def build_predict_form_fields(X_train):
    fields = []
    for col in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            fields.append({"name": col, "type": "number", "default": float(X_train[col].median())})
        else:
            options = sorted(X_train[col].dropna().unique().tolist())
            fields.append({"name": col, "type": "select", "options": options})
    return fields


# ---------------------------------------------------------------------------
# Home
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    n_models = len(classification_models()) + len(regression_models()) + 2
    return render_template("home.html", n_models=n_models)


# ---------------------------------------------------------------------------
# Shared supervised-learning flow (classification + regression)
# ---------------------------------------------------------------------------
def supervised_view(task):
    """task is 'classification' or 'regression'."""
    st = state()
    key = f"{task}_"

    if request.method == "POST" and request.form.get("action") == "upload":
        f = request.files.get("dataset")
        try:
            df = read_upload(f)
            st[key + "df"] = df
            st.pop(key + "automl", None)
        except DatasetError as e:
            return render_template("task.html", task=task, error=str(e), stage="upload")

    if request.method == "POST" and request.form.get("action") == "run":
        df = st.get(key + "df")
        target_col = request.form["target_col"]
        test_size = float(request.form["test_size"])
        random_state = int(request.form["random_state"])
        strategy = request.form["strategy"]
        primary_metric = request.form["primary_metric"]
        handle_imbalance = request.form.get("handle_imbalance") == "on"
        model_names = request.form.getlist("model_names")

        work_df = df.copy()
        work_df, _ = remove_duplicate_rows(work_df)
        const_cols = profiler.get_constant_columns(work_df.drop(columns=[target_col], errors="ignore"))
        work_df = drop_columns(work_df, const_cols)
        dt_cols = profiler.get_datetime_features(work_df.drop(columns=[target_col], errors="ignore"))
        work_df, _ = engineer_datetime_features(work_df, dt_cols)

        X = work_df.drop(columns=[target_col])
        y = work_df[target_col]

        models = get_models_for_strategy(task, strategy, random_state, model_names or None)
        cls = AutoMLClassifier if task == "classification" else AutoMLRegressor
        automl = cls(models=models, test_size=test_size, random_state=random_state)
        try:
            if task == "classification":
                automl.fit(X, y, primary_metric=primary_metric, handle_imbalance=handle_imbalance)
            else:
                automl.fit(X, y, primary_metric=primary_metric)
            automl.tune_best_model(strategy=strategy)
        except (ValueError, RuntimeError) as e:
            return render_template("task.html", task=task, error=f"Training failed: {e}",
                                    stage="configure", **profile_ctx(df, task))

        st[key + "automl"] = automl
        st[key + "target"] = target_col
        st[key + "metric"] = primary_metric
        st[key + "random_state"] = random_state

    if request.method == "POST" and request.form.get("action") == "predict":
        automl = st.get(key + "automl")
        input_data = {c: request.form.get(f"feat_{c}") for c in automl._X_train.columns}
        input_df = pd.DataFrame([input_data])
        for c in automl._X_train.columns:
            if pd.api.types.is_numeric_dtype(automl._X_train[c]):
                input_df[c] = pd.to_numeric(input_df[c])
        try:
            pred = automl.final_model.predict(input_df)[0]
            st[key + "prediction"] = str(pred)
            if task == "classification" and hasattr(automl.final_model.named_steps["classifier"], "predict_proba"):
                proba = automl.final_model.predict_proba(input_df)[0]
                st[key + "prediction_confidence"] = f"{max(proba):.1%}"
        except Exception as e:  # noqa: BLE001
            st[key + "prediction"] = None
            st[key + "predict_error"] = str(e)

    df = st.get(key + "df")
    if df is None:
        return render_template("task.html", task=task, stage="upload")

    automl = st.get(key + "automl")
    if automl is None:
        return render_template("task.html", task=task, stage="configure", **profile_ctx(df, task))

    return render_template(
        "task.html", task=task, stage="results", automl=automl,
        target=st.get(key + "target"), metric=st.get(key + "metric"),
        random_state=st.get(key + "random_state"),
        prediction=st.pop(key + "prediction", None),
        prediction_confidence=st.pop(key + "prediction_confidence", None),
        predict_error=st.pop(key + "predict_error", None),
        predict_fields=build_predict_form_fields(automl._X_train),
        **results_ctx(automl, task, st.get(key + "metric")),
        **profile_ctx(df, task),
    )


def profile_ctx(df, task):
    summary = profiler.get_dataset_summary(df)
    numeric_cols = profiler.get_numeric_features(df)
    suggested = profiler.suggest_target_columns(df)
    if task == "regression":
        suggested = [c for c in suggested if c in numeric_cols] or numeric_cols
    default_target = suggested[0] if suggested else df.columns[-1]
    model_choices = list(classification_models().keys()) if task == "classification" else list(regression_models().keys())
    return {
        "summary": summary,
        "columns": df.columns.tolist(),
        "default_target": default_target,
        "preview_rows": df.head().to_html(classes="table table-sm table-dark", index=False),
        "strategies": list(STRATEGIES[task].keys()),
        "model_choices": model_choices,
        "default_models": STRATEGIES[task]["⚖ Balanced"],
    }


def results_ctx(automl, task, metric):
    valid = {k: v for k, v in automl.results.items() if "error" not in v}
    rows = []
    for name, res in valid.items():
        row = {"Model": name, **{k: v for k, v in res["metrics"].items()},
               "CV Mean": res["cv_mean"], "CV Std": res["cv_std"], "Training Time (s)": res["training_time"]}
        rows.append(row)
    lb_df = pd.DataFrame(rows)
    sort_col = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc",
                "r2": "r2", "rmse": "rmse", "mae": "mae"}[metric]
    ascending = metric in ("rmse", "mae")
    lb_df = lb_df.sort_values(sort_col, ascending=ascending, na_position="last").reset_index(drop=True)
    lb_df.insert(0, "Rank", range(1, len(lb_df) + 1))

    # leaderboard bar chart
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(lb_df["Model"], lb_df[sort_col], color="#4da3ff")
    ax.set_ylabel(sort_col)
    ax.set_title("Model Comparison")
    plt.xticks(rotation=30, ha="right")
    style_ax(ax)
    leaderboard_chart = fig_to_b64(fig)

    best = automl.best_model
    best_res = automl.results[best]

    charts = {}
    if task == "classification":
        y_test, y_pred = best_res["y_test"], best_res["y_pred"]
        cm = pd.crosstab(pd.Series(y_test, name="Actual"), pd.Series(y_pred, name="Predicted"))
        fig, ax = plt.subplots(figsize=(4.5, 4))
        im = ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(cm.columns))); ax.set_xticklabels(cm.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(cm.index))); ax.set_yticklabels(cm.index)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, cm.values[i, j], ha="center", va="center", color="black")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion Matrix")
        style_ax(ax)
        charts["confusion_matrix"] = fig_to_b64(fig)

        y_proba, classes = best_res.get("y_proba"), best_res.get("classes")
        if y_proba is not None:
            roc_data = get_roc_curve_data(y_test, y_proba, classes)
            if roc_data and roc_data["type"] == "binary":
                fig, ax = plt.subplots(figsize=(5, 4))
                ax.plot(roc_data["fpr"], roc_data["tpr"], color="#4da3ff")
                ax.plot([0, 1], [0, 1], "--", color="gray")
                ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
                ax.set_title(f"ROC Curve (AUC={roc_data['auc']:.3f})")
                style_ax(ax)
                charts["roc"] = fig_to_b64(fig)
    else:
        y_test = np.array(best_res["y_test"]); y_pred = np.array(best_res["y_pred"])
        residuals = y_test - y_pred
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_test, y_pred, alpha=0.6, color="#4da3ff")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "--", color="red")
        ax.set_xlabel("Actual"); ax.set_ylabel("Predicted"); ax.set_title("Actual vs Predicted")
        style_ax(ax)
        charts["actual_vs_pred"] = fig_to_b64(fig)

        fig, ax = plt.subplots(figsize=(5, 4))
        ax.scatter(y_pred, residuals, alpha=0.6, color="#4da3ff")
        ax.axhline(0, ls="--", color="red")
        ax.set_xlabel("Predicted"); ax.set_ylabel("Residual"); ax.set_title("Residual Plot")
        style_ax(ax)
        charts["residuals"] = fig_to_b64(fig)

    # feature importance
    step_name = "classifier" if task == "classification" else "regressor"
    importance_df, importance_method = get_feature_importance(
        automl.final_model, step_name, X_test=automl._X_test, y_test=automl._y_test,
        scoring=automl._scoring, random_state=automl.random_state,
    )
    if importance_df is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(importance_df["Feature"][::-1], importance_df["Importance"][::-1], color="#4da3ff")
        ax.set_title(f"Top Feature Importance ({importance_method})")
        style_ax(ax)
        charts["importance"] = fig_to_b64(fig)

    return {
        "leaderboard": lb_df.round(4).to_html(classes="table table-sm table-dark", index=False),
        "leaderboard_chart": leaderboard_chart,
        "best_model": best, "best_res": best_res, "charts": charts,
        "valid_count": len(valid), "importance_df": importance_df,
    }


def style_ax(ax):
    ax.set_facecolor("#111b2e")
    ax.figure.patch.set_facecolor("#111b2e")
    for spine in ax.spines.values():
        spine.set_color("#223047")
    ax.tick_params(colors="#c3ceE0")
    ax.title.set_color("#e6ecf5")
    ax.xaxis.label.set_color("#c3ceE0")
    ax.yaxis.label.set_color("#c3ceE0")


@app.route("/classification", methods=["GET", "POST"])
def classification():
    return supervised_view("classification")


@app.route("/regression", methods=["GET", "POST"])
def regression():
    return supervised_view("regression")


@app.route("/<task>/reset", methods=["POST"])
def reset_task(task):
    st = state()
    prefix = "clu_" if task == "clustering" else f"{task}_"
    for k in list(st.keys()):
        if k.startswith(prefix):
            st.pop(k)
    return redirect(url_for(task))


@app.route("/<task>/download/<kind>")
def download(task, kind):
    st = state()
    automl = st.get(f"{task}_automl")
    if automl is None:
        return redirect(url_for(task))
    target = st.get(f"{task}_target")
    metric = st.get(f"{task}_metric")
    ctx = results_ctx(automl, task, metric)
    best_res = ctx["best_res"]

    if kind == "model":
        buf = io.BytesIO()
        automl.save_model(buf)
        buf.seek(0)
        return send_file(buf, download_name=f"{task}_model.joblib", as_attachment=True)

    if kind == "metadata":
        metadata = {
            "task": task, "target": target, "model": automl.best_model,
            "metrics": {k: v for k, v in best_res["metrics"].items()},
            "features": list(automl._X_train.columns), "timestamp": datetime.now().isoformat(),
            "training_time": best_res["training_time"],
            "tuned_parameters": automl.tuning_info.get("best_params") if automl.tuning_info and automl.tuning_info.get("tuned") else None,
        }
        buf = io.BytesIO(json.dumps(metadata, indent=2, default=str).encode())
        return send_file(buf, download_name="metadata.json", as_attachment=True, mimetype="application/json")

    if kind == "report":
        df = st.get(f"{task}_df")
        summary = profiler.get_dataset_summary(df)
        lb_rows = []
        for name, res in automl.results.items():
            if "error" in res:
                continue
            lb_rows.append({"Model": name, **res["metrics"], "CV Mean": res["cv_mean"], "CV Std": res["cv_std"]})
        html_report = generate_html_report({
            "title": f"AutoML Studio — {task.title()} Report", "task": task.title(), "target": target,
            "problem_type": task.title(), "dataset_summary": summary,
            "leaderboard": pd.DataFrame(lb_rows).round(4), "best_model": automl.best_model,
            "best_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in best_res["metrics"].items()},
            "cv": {"CV Mean": round(best_res["cv_mean"], 4) if best_res["cv_mean"] else "—",
                   "CV Std": round(best_res["cv_std"], 4) if best_res["cv_std"] else "—"},
            "tuning": automl.tuning_info.get("best_params") if automl.tuning_info and automl.tuning_info.get("tuned") else {"tuned": False},
            "feature_importance": ctx["importance_df"],
        })
        buf = io.BytesIO(html_report.encode())
        return send_file(buf, download_name=f"{task}_report.html", as_attachment=True, mimetype="text/html")

    if kind == "modelcard":
        model_card = generate_model_card({
            "title": f"AutoML Studio — {task.title()} Model", "problem_type": task.title(),
            "target": target, "features": list(automl._X_train.columns),
            "preprocessing": "Median-impute + standard-scale numeric features; "
                              "most-frequent-impute + one-hot-encode categorical features "
                              "(fit on the training split only).",
            "model": automl.best_model, "cv_strategy": automl.cv_strategy,
            "primary_metric": metric,
            "cv_score": (f"{best_res['cv_mean']:.4f} ± {best_res['cv_std']:.4f}"
                         if best_res["cv_mean"] is not None else "—"),
            "test_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in best_res["metrics"].items()},
            "warnings": automl.cv_warnings,
        })
        buf = io.BytesIO(model_card.encode())
        return send_file(buf, download_name="model_card.md", as_attachment=True, mimetype="text/markdown")

    return redirect(url_for(task))


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------
@app.route("/clustering", methods=["GET", "POST"])
def clustering():
    st = state()

    if request.method == "POST" and request.form.get("action") == "upload":
        f = request.files.get("dataset")
        try:
            df = read_upload(f)
            st["clu_df"] = df
            st.pop("clu_engine", None)
        except DatasetError as e:
            return render_template("clustering.html", error=str(e), stage="upload")

    if request.method == "POST" and request.form.get("action") == "run":
        df = st["clu_df"]
        feature_cols = request.form.getlist("feature_cols")
        label_col = request.form.get("label_col") or "None"
        random_state = int(request.form["random_state"])
        algorithm = request.form["algorithm"]

        work_df = df[feature_cols].copy()
        work_df, _ = remove_duplicate_rows(work_df)
        const_cols = profiler.get_constant_columns(work_df)
        work_df = drop_columns(work_df, const_cols)

        preprocessor = build_preprocessor(work_df)
        X_processed = preprocessor.fit_transform(work_df)
        if hasattr(X_processed, "toarray"):
            X_processed = X_processed.toarray()

        engine = AutoMLUnsupervised(random_state=random_state)
        n_comp = min(3, X_processed.shape[1])
        engine.run_pca(X_processed, n_components=max(n_comp, 2) if X_processed.shape[1] >= 2 else 1)

        if algorithm == "kmeans":
            engine.run_kmeans(X_processed)
        else:
            eps = float(request.form["eps"]); min_samples = int(request.form["min_samples"])
            engine.run_dbscan(X_processed, eps=eps, min_samples=min_samples)

        st["clu_engine"] = engine
        st["clu_work_df"] = work_df
        st["clu_labels"] = df.loc[work_df.index, label_col] if label_col != "None" else None

    df = st.get("clu_df")
    if df is None:
        return render_template("clustering.html", stage="upload")

    engine = st.get("clu_engine")
    if engine is None:
        summary = profiler.get_dataset_summary(df)
        return render_template(
            "clustering.html", stage="configure", columns=df.columns.tolist(),
            numeric_cols=profiler.get_numeric_features(df) or df.columns.tolist(),
            summary=summary, preview_rows=df.head().to_html(classes="table table-sm table-dark", index=False),
        )

    algo_name = "KMeans" if "KMeans" in engine.results else "DBSCAN"
    result = engine.results[algo_name]
    labels = result["labels"]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    dist = pd.Series(labels).value_counts().sort_index()
    ax.bar(dist.index.astype(str), dist.values, color="#4da3ff")
    ax.set_xlabel("Cluster"); ax.set_ylabel("Count"); ax.set_title("Points per Cluster")
    style_ax(ax)
    dist_chart = fig_to_b64(fig)

    scan_chart = None
    if algo_name == "KMeans" and not result["scan"].empty:
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(result["scan"]["k"], result["scan"]["silhouette_score"], marker="o", color="#4da3ff")
        ax.set_xlabel("k"); ax.set_ylabel("Silhouette Score"); ax.set_title("Silhouette Score vs k")
        style_ax(ax)
        scan_chart = fig_to_b64(fig)

    pca_chart = None
    if "PCA" in engine.results:
        pca_data = np.array(engine.results["PCA"]["transformed"])
        if pca_data.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(6, 4.5))
            scatter = ax.scatter(pca_data[:, 0], pca_data[:, 1], c=labels, cmap="tab10", alpha=0.75)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_title("Clusters (PCA-reduced)")
            style_ax(ax)
            pca_chart = fig_to_b64(fig)

    label_comparison = None
    if st.get("clu_labels") is not None:
        comp = pd.crosstab(pd.Series(labels, name="Cluster"), pd.Series(st["clu_labels"].values, name="Label"))
        label_comparison = comp.to_html(classes="table table-sm table-dark")

    return render_template(
        "clustering.html", stage="results", algo_name=algo_name, result=result,
        dist_chart=dist_chart, scan_chart=scan_chart, pca_chart=pca_chart,
        label_comparison=label_comparison,
        columns=df.columns.tolist(), numeric_cols=profiler.get_numeric_features(df) or df.columns.tolist(),
        summary=profiler.get_dataset_summary(df),
        preview_rows=df.head().to_html(classes="table table-sm table-dark", index=False),
    )


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    # debug/reloader only when running locally (Render sets PORT itself)
    local_dev = "PORT" not in os.environ
    app.run(host="0.0.0.0", port=port, debug=local_dev, use_reloader=False)
