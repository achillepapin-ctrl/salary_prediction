# Salary prediction - from notebook to MLOps workflow

## 1. Framing (learning questions)

| Question | Answer |
| --- | --- |
| What is the task? | Binary classification of the UCI Census Income (Adult) data: `salary` is `<=50k` or `>50k`. |
| Which business decision depends on it? | Targeting or pre-screening people by income bracket (marketing segment, eligibility pre-check). A false positive wastes an offer on someone below 50k; a false negative misses a high-income prospect. |
| Which metric measures success? | F1-score on the positive class `>50k` (the classes are imbalanced, ~24% `>50k`). Accuracy, precision and recall are also reported. |
| Which data is required? | The 14 census features (6 numeric, 8 categorical) and the label, located through `confs/data_catalog.yaml`. |
| How do training and inference stay reproducible? | Fixed seed (42); dependencies locked in `uv.lock`; data version = SHA-256 of the raw file plus the Delta Lake table version; Git commit, parameters and metrics logged in MLflow; preprocessing and model saved together as one scikit-learn `Pipeline`. |
| How does an experiment become a deployable model? | The winner is chosen on cross-validated F1, confirmed once on the test set, then logged and registered in the MLflow Model Registry (`salary_prediction_classifier`, alias `@staging`) with the dataset version and Git commit as tags. It is promoted to production only after staging tests pass. |

## 2. Reproduce the results

```bash
uv sync --all-groups                                   # or: make installers ENV=local
uv run pytest                                          # unit tests
uv run python -m salary_prediction.job.pipeline        # data -> models -> MLflow -> registry
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000, experiment `salary_prediction`. The winning run is named `winner_<model>` and tagged `winner=true`. The comparison report is written to `outputs/model_comparison.md`.

## 3. From notebook to modules

| Notebook step | Module | Function |
| --- | --- | --- |
| Read the configuration | `io/config_loader.py` | `load_dataset_catalog`, `resolve_project_path` |
| Download / read / save data | `io/data_loader.py` | `ensure_raw_data`, `load_raw_data`, `save_processed_data` |
| Clean and normalize | `job/preprocessing.py` | `clean_data`, `normalize_salary_labels` |
| Validate quality | `job/preprocessing.py` | `get_data_schema`, `validate_data` (Pandera) |
| Split | `job/splitting.py` | `split_data` |
| Preprocessing + models | `job/training.py` | `build_pipeline`, `get_candidate_models`, `cross_validated_predictions` |
| Metrics and comparison | `job/evaluation.py` | `compute_metrics`, `comparison_table`, `select_best_model` |
| Orchestration and MLflow | `job/pipeline.py` | `run_pipeline` |
| Prediction | `job/inference.py` | `load_model`, `predict` |
| Shared values / logging | `commons/constants.py`, `commons/utils.py` | seed, labels, features, logger, Git commit, data hash |

Rules applied: one responsibility per module; explicit inputs and outputs; all file I/O sits in `io/`; the notebook only calls these functions; reusable behaviour is covered by `tests/unit_tests/`.

## 4. Data choices

- `?` is an unknown value, and those rows are removed from the baseline.
- Text is trimmed and lowercased, and labels are normalized to `<=50k` / `>50k`.
- Duplicates are removed before the split.
- The split is stratified, uses seed 42 and keeps 20% for test. The test set is never used for model selection.
- The processed data is saved as Parquet (`data/processed/adult_cleaned.parquet`) and as a Delta Lake table (`data/processed/salaries_delta`) that supports time travel with `load_delta_version(path, version)`.

## 5. Model limitations

- The data comes from the 1994 US census. Salaries and occupations have changed since then, so predictions do not apply to today's population.
- Rows with unknown values were dropped, so some groups are under-represented.
- Sensitive attributes (sex, race, native country) are used as features and may reproduce historical bias. Fairness checks are needed before any real use.
- `capital_gain = 99999` and `hours_per_week = 99` are capping codes that were kept as-is.

## 6. Prediction service and monitoring (next steps)

`job/inference.py::predict` accepts a dict, a list or a DataFrame. It checks that every feature is present and validates the values with Pandera. It then applies the saved pipeline (it never retrains) and returns the label, the probability of `>50k` and the model version.

A deployed service (for example FastAPI) would add:
- a `/health` endpoint;
- a `/predict` endpoint with input and output schemas;
- clear error handling and request logging;
- a `/metadata` endpoint (model version, data version, Git commit).

The service would be monitored for:
- data quality (missing values, invalid categories);
- data drift (feature distributions);
- prediction drift (share of `>50k`);
- model quality (F1 once true labels arrive);
- system health (latency, errors, uptime);
- traceability (model, data and code versions).
