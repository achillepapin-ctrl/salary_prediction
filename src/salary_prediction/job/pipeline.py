"""End-to-end training pipeline: catalog -> data -> models -> MLflow -> registry.

Run it with:  uv run python -m salary_prediction.job.pipeline
"""

from __future__ import annotations

from pathlib import Path

from salary_prediction.commons.constants import (
    CATEGORICAL_FEATURES,
    MLFLOW_EXPERIMENT_NAME,
    MODEL_ALIAS,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    REGISTERED_MODEL_NAME,
)
from salary_prediction.commons.utils import (
    file_sha256,
    get_git_commit,
    get_logger,
    get_mlflow_tracking_uri,
)
from salary_prediction.io.config_loader import load_dataset_catalog, resolve_project_path
from salary_prediction.io.data_loader import ensure_raw_data, load_raw_data, save_processed_data
from salary_prediction.job.evaluation import compute_metrics, comparison_markdown, select_best_model
from salary_prediction.job.preprocessing import clean_data, validate_data
from salary_prediction.job.splitting import split_data
from salary_prediction.job.training import (
    build_pipeline,
    cross_validated_predictions,
    get_candidate_models,
    train_pipeline,
)

logger = get_logger(__name__)

MODEL_LIMITATIONS = (
    "Trained on the 1994 US Census (Adult) extract: income levels, occupations and "
    "inflation have changed, so predictions are not valid for today's salaries. "
    "Rows with unknown values ('?') were dropped, so people with missing workclass/"
    "occupation/country are under-represented. Classes are imbalanced (~25% '>50k'). "
    "Sensitive attributes (sex, race, native_country) are used as features and can "
    "carry historical bias: check fairness metrics before any real use."
)


def _simple_params(params: dict) -> dict:
    return {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool, type(None)))}


def _setup_mlflow():
    import mlflow

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(
            MLFLOW_EXPERIMENT_NAME,
            artifact_location=(PROJECT_ROOT / "mlruns").as_uri(),
        )
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    return mlflow


# Recent MLflow saves scikit-learn models with skops, which refuses unknown types
# by default. The tree structure of our own random forest is safe to trust.
SKOPS_TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]


def _log_model(mlflow, pipeline, signature, register: bool = True):
    kwargs = {"signature": signature}
    if register:
        kwargs["registered_model_name"] = REGISTERED_MODEL_NAME
    attempts = [
        {"name": "model", "skops_trusted_types": SKOPS_TRUSTED_TYPES},  # MLflow 3.x with skops
        {"name": "model"},                                              # MLflow 3.x
        {"artifact_path": "model"},                                     # MLflow 2.x
    ]
    for extra in attempts:
        try:
            return mlflow.sklearn.log_model(pipeline, **extra, **kwargs)
        except TypeError:  # parameter not supported by this MLflow version
            continue
    raise RuntimeError("Could not log the model with this MLflow version")


def run_pipeline(catalog=None, dataset: str = "adult", register: bool = True) -> dict:
    """Run the full experiment and return a summary dictionary."""
    catalog = catalog if catalog is not None else load_dataset_catalog()
    cfg = catalog.datasets[dataset]
    target = cfg.target_column
    seed = int(cfg.get("random_seed", 42))
    test_size = float(cfg.get("test_size", 0.2))
    cv_folds = int(cfg.get("cv_folds", 5))

    # 1. Data: ingest, clean, validate, save (versioned)
    raw_path = ensure_raw_data(resolve_project_path(cfg.raw_path), list(cfg.get("source_urls", [])))
    raw = load_raw_data(raw_path)
    cleaned = validate_data(clean_data(raw, target))
    storage = save_processed_data(
        cleaned,
        parquet_path=resolve_project_path(cfg.processed_path) if cfg.get("processed_path") else None,
        delta_path=resolve_project_path(cfg.delta_path) if cfg.get("delta_path") else None,
    )
    dataset_version = f"sha256:{file_sha256(raw_path)}"
    logger.info("Raw %s -> cleaned %s | dataset version %s", raw.shape, cleaned.shape, dataset_version)

    # 2. Reproducible split
    x_train, x_test, y_train, y_test = split_data(cleaned, target, test_size, seed)
    logger.info("Train %d rows | test %d rows", len(x_train), len(x_test))

    # 3. MLflow tracking
    mlflow = _setup_mlflow()
    git_commit = get_git_commit()
    common_params = {
        "dataset_name": cfg.get("name", dataset),
        "dataset_version": dataset_version,
        "delta_version": storage.get("delta_version"),
        "git_commit": git_commit,
        "random_seed": seed,
        "test_size": test_size,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "cv_folds": cv_folds,
        "preprocessing": "drop '?' rows; strip+lowercase text; drop duplicates; "
        "StandardScaler(numeric) + OneHotEncoder(handle_unknown=ignore)",
        "numeric_features": ",".join(NUMERIC_FEATURES),
        "categorical_features": ",".join(CATEGORICAL_FEATURES),
    }

    # 4. Model selection on cross-validated F1 (training data only)
    cv_results, cv_run_ids = {}, {}
    for name, model in get_candidate_models(seed).items():
        pipeline = build_pipeline(model)
        with mlflow.start_run(run_name=f"cv_{name}") as run:
            mlflow.set_tags({"stage": "model_selection", "model_name": name})
            mlflow.log_params({**common_params, "model_name": name})
            mlflow.log_params({f"model__{k}": v for k, v in _simple_params(model.get_params()).items()})
            predictions = cross_validated_predictions(pipeline, x_train, y_train, seed, cv_folds)
            metrics = compute_metrics(y_train, predictions)
            mlflow.log_metrics({f"cv_{k}": v for k, v in metrics.items() if k != "confusion_matrix"})
            mlflow.log_dict({"labels": ["<=50k", ">50k"], "matrix": metrics["confusion_matrix"]},
                            "cv_confusion_matrix.json")
            cv_results[name], cv_run_ids[name] = metrics, run.info.run_id
            logger.info("%s | CV F1 = %.4f", name, metrics["f1"])

    winner = select_best_model(cv_results, "f1")
    logger.info("Winner on CV F1: %s", winner)
    client = mlflow.MlflowClient()
    client.set_tag(cv_run_ids[winner], "winner", "true")

    # 5. Final training on the full train set, single confirmation on the test set
    final_model = get_candidate_models(seed)[winner]
    fitted = train_pipeline(build_pipeline(final_model), x_train, y_train)
    test_metrics = compute_metrics(y_test, fitted.predict(x_test))

    report = (
        "# Model comparison report\n\n"
        f"- Dataset: `{common_params['dataset_name']}` version `{dataset_version}`"
        f" (Delta version {storage.get('delta_version')})\n"
        f"- Git commit: `{git_commit}`\n"
        f"- Seed: {seed} | train rows: {len(x_train)} | test rows: {len(x_test)}\n"
        f"- Selection metric: {cv_folds}-fold cross-validated F1 on the training set "
        "(positive label `>50k`)\n\n"
        "## Cross-validation (training set only)\n\n"
        f"{comparison_markdown(cv_results)}\n\n"
        f"## Winner: `{winner}` - single confirmation on the test set\n\n"
        f"{comparison_markdown({winner: test_metrics})}\n\n"
        "Confusion matrix order: rows = true label, columns = predicted label, "
        "[<=50k, >50k]. FP = predicted >50k but true <=50k; FN = predicted <=50k but true >50k.\n\n"
        f"## Limitations\n\n{MODEL_LIMITATIONS}\n"
    )

    from mlflow.models import infer_signature

    signature = infer_signature(x_train.head(20), fitted.predict(x_train.head(20)))
    with mlflow.start_run(run_name=f"winner_{winner}") as run:
        mlflow.set_tags({"stage": "final_training", "model_name": winner, "winner": "true",
                         "cv_run_id": cv_run_ids[winner]})
        mlflow.log_params({**common_params, "model_name": winner})
        mlflow.log_params({f"model__{k}": v for k, v in _simple_params(final_model.get_params()).items()})
        mlflow.log_metrics({f"cv_{k}": v for k, v in cv_results[winner].items() if k != "confusion_matrix"})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items() if k != "confusion_matrix"})
        mlflow.log_dict({"labels": ["<=50k", ">50k"], "matrix": test_metrics["confusion_matrix"]},
                        "test_confusion_matrix.json")
        mlflow.log_text(report, "model_comparison.md")
        _log_model(mlflow, fitted, signature, register=register)
        winner_run_id = run.info.run_id

    # 6. Model registry: alias + traceability tags + limitations
    model_version = None
    if register:
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        model_version = next(v.version for v in versions if v.run_id == winner_run_id)
        client.set_registered_model_alias(REGISTERED_MODEL_NAME, MODEL_ALIAS, model_version)
        for key, value in {"dataset_version": dataset_version, "git_commit": git_commit,
                           "delta_version": storage.get("delta_version"), "model_name": winner}.items():
            client.set_model_version_tag(REGISTERED_MODEL_NAME, model_version, key, str(value))
        client.update_model_version(REGISTERED_MODEL_NAME, model_version, description=MODEL_LIMITATIONS)
        report += (f"\n## Registry\n\n`{REGISTERED_MODEL_NAME}` version {model_version}, alias "
                   f"`@{MODEL_ALIAS}` (not promoted to production before staging tests pass).\n"
                   f"MLflow winner run: `{winner_run_id}`\n")
        logger.info("Registered %s v%s with alias @%s", REGISTERED_MODEL_NAME, model_version, MODEL_ALIAS)

    report_path = PROJECT_ROOT / "outputs" / "model_comparison.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    logger.info("Report written to %s", report_path)

    return {
        "winner": winner,
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "cv_run_ids": cv_run_ids,
        "winner_run_id": winner_run_id,
        "model_version": model_version,
        "dataset_version": dataset_version,
        "storage": storage,
        "report_path": str(report_path),
        "raw_shape": raw.shape,
        "cleaned_shape": cleaned.shape,
    }


if __name__ == "__main__":
    summary = run_pipeline()
    print(Path(summary["report_path"]).read_text(encoding="utf-8"))
