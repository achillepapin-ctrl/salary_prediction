from salary_prediction.job.splitting import split_data


def test_split_is_reproducible(clean_df):
    first = split_data(clean_df, "salary", test_size=0.25, seed=42)
    second = split_data(clean_df, "salary", test_size=0.25, seed=42)

    for a, b in zip(first, second):
        assert a.index.tolist() == b.index.tolist()


def test_split_sizes_and_stratification(clean_df):
    x_train, x_test, y_train, y_test = split_data(clean_df, "salary", test_size=0.25, seed=42)

    assert len(x_train) == 60 and len(x_test) == 20
    assert "salary" not in x_train.columns
    overall = clean_df["salary"].value_counts(normalize=True)
    test_share = y_test.value_counts(normalize=True)
    assert abs(overall[">50k"] - test_share[">50k"]) < 0.06


def test_different_seed_gives_different_split(clean_df):
    _, x_test_a, _, _ = split_data(clean_df, "salary", seed=1)
    _, x_test_b, _, _ = split_data(clean_df, "salary", seed=2)
    assert x_test_a.index.tolist() != x_test_b.index.tolist()
