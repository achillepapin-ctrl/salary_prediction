from sklearn.linear_model import LogisticRegression

from salary_prediction.job.evaluation import (
    METRIC_NAMES,
    comparison_table,
    compute_metrics,
    select_best_model,
)
from salary_prediction.job.inference import predict
from salary_prediction.job.splitting import split_data
from salary_prediction.job.training import (
    build_pipeline,
    cross_validated_predictions,
    get_candidate_models,
    train_pipeline,
)


def test_metric_output_structure():
    y_true = ["<=50k", ">50k", ">50k", "<=50k"]
    y_pred = ["<=50k", ">50k", "<=50k", ">50k"]

    metrics = compute_metrics(y_true, y_pred)

    assert set(METRIC_NAMES) <= set(metrics)
    assert all(0.0 <= metrics[name] <= 1.0 for name in METRIC_NAMES)
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]


def test_comparison_and_selection():
    results = {
        "a": compute_metrics([">50k", "<=50k"], [">50k", "<=50k"]),
        "b": compute_metrics([">50k", "<=50k"], ["<=50k", "<=50k"]),
    }
    assert select_best_model(results) == "a"
    table = comparison_table(results)
    assert list(table.index) == ["a", "b"]
    assert {"f1", "TP", "FP"} <= set(table.columns)


def test_at_least_two_candidate_models():
    assert len(get_candidate_models()) >= 2


def test_pipeline_trains_and_predicts(clean_df):
    x_train, x_test, y_train, y_test = split_data(clean_df, "salary", test_size=0.25, seed=42)
    pipeline = build_pipeline(LogisticRegression(max_iter=500))

    oof = cross_validated_predictions(pipeline, x_train, y_train, n_splits=3)
    fitted = train_pipeline(pipeline, x_train, y_train)

    assert len(oof) == len(x_train)
    assert set(fitted.predict(x_test)) <= {"<=50k", ">50k"}


def test_inference_returns_label_probability_and_version(clean_df):
    x_train, _, y_train, _ = split_data(clean_df, "salary", test_size=0.25, seed=42)
    fitted = train_pipeline(build_pipeline(LogisticRegression(max_iter=500)), x_train, y_train)
    record = clean_df.drop(columns=["salary"]).iloc[0].to_dict()
    record["workclass"] = "  PRIVATE "  # raw-looking input is normalized

    result = predict(record, fitted, model_version="7")

    assert result[0]["label"] in {"<=50k", ">50k"}
    assert 0.0 <= result[0]["probability_gt_50k"] <= 1.0
    assert result[0]["model_version"] == "7"
