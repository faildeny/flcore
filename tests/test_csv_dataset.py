import numpy as np
import pandas as pd
import pytest
import yaml

from flcore import datasets
from flcore.datasets import load_dataset

N_ROWS = 300
CENTERS = ["site_a", "site_b", "site_c"]


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "center_id": rng.choice(CENTERS, N_ROWS, p=[0.5, 0.3, 0.2]),
        "Age": rng.normal(60, 10, N_ROWS),
        "BMI": rng.normal(25, 4, N_ROWS),
        "Outcome": rng.integers(0, 2, N_ROWS),
    })


@pytest.fixture
def make_config(tmp_path):
    def _make_config(data, **overrides):
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)
        csv_path = tmp_path / "data.csv"
        data.to_csv(csv_path, index=False)
        config.update({
            "dataset": "csv", "csv_path": str(csv_path), "target_name": "Outcome",
            "feature_names": None, "num_clients": 3, **overrides,
        })
        return config
    return _make_config


def client_size(config, client_id):
    return sum(len(y) for _, y in load_dataset(config, client_id))


@pytest.mark.parametrize("feature_names", [None, ["Age", "BMI"], "Age, BMI"])
def test_clients_load_rows_of_their_center(data, make_config, feature_names):
    config = make_config(data, feature_names=feature_names)
    for client_id, center in enumerate(CENTERS):
        (X_train, _), _, _ = load_dataset(config, client_id)
        assert list(X_train.columns) == ["Age", "BMI"]
        assert set(data["center_id"].iloc[datasets.test_meta["patient_id"]]) == {center}
        assert client_size(config, client_id) == (data["center_id"] == center).sum()


def test_numeric_ids_and_custom_column_name(data, make_config):
    # 2 < 10 only if the ids are sorted as numbers
    data["hospital"] = data.pop("center_id").map({"site_a": 10, "site_b": 2, "site_c": 30})
    config = make_config(data, center_id_name="hospital")
    expected = [(data["hospital"] == center).sum() for center in (2, 10, 30)]
    assert [client_size(config, i) for i in range(3)] == expected


@pytest.mark.parametrize("alpha", [0.7, None])
@pytest.mark.parametrize("num_clients", [2, 5])
def test_simulated_split_without_center_id(data, make_config, alpha, num_clients):
    config = make_config(data.drop(columns="center_id"), dirichlet_alpha=alpha, num_clients=num_clients)
    sizes = [client_size(config, i) for i in range(num_clients)]
    assert sum(sizes) == N_ROWS
    if alpha is None:
        assert max(sizes) - min(sizes) <= 1


def test_invalid_centers(data, make_config):
    with pytest.raises(ValueError, match="only 3 centers"):
        load_dataset(make_config(data, num_clients=4), 0)
    with pytest.raises(ValueError, match="'hospital' not found"):
        load_dataset(make_config(data, center_id_name="hospital"), 0)
    data.loc[0, "center_id"] = None
    with pytest.raises(ValueError, match="1 rows without a value"):
        load_dataset(make_config(data), 0)


def loaded_features(config, client_id):
    train, test, val = load_dataset(config, client_id)
    assert list(train[0].columns) == list(test[0].columns) == list(val[0].columns)
    return list(train[0].columns)


def train_rows(data, config):
    """Positions of the training rows of all centers."""
    rows = set(range(len(data)))
    for client_id in range(config["num_clients"]):
        datasets.prepare_dataset(
            data[["Age"]], data["Outcome"], client_id, config,
            datasets.get_csv_center_indices(data["center_id"], config),
        )
        rows -= set(datasets.test_meta["patient_id"])
    return sorted(rows)


@pytest.mark.parametrize("method", ["reference", "equal_aggregate", "weighted_aggregate"])
@pytest.mark.parametrize("limit, expected", [(0.25, ["Age"]), (0.7, ["Age", "BMI"]), (None, ["Age", "BMI"])])
def test_high_missingness_feature_excluded(data, make_config, method, limit, expected):
    # Missing only at the largest center: the other clients must exclude the feature too
    rows = data.index[data["center_id"] == "site_a"]
    data.loc[rows[: int(0.9 * len(rows))], "BMI"] = np.nan
    config = make_config(data, max_missing_fraction=limit, data_preprocessing_method=method)
    for client_id in range(3):
        assert loaded_features(config, client_id) == expected


def test_missingness_limit_is_exclusive_and_ignores_test_rows(data, make_config):
    config = make_config(data)
    rows = train_rows(data, config)
    n_missing = len(rows) // 4
    # All held-out rows are missing, but only the training rows count
    data.loc[data.index.difference(rows), "BMI"] = np.nan
    data.loc[rows[:n_missing], "BMI"] = np.nan
    fraction = n_missing / len(rows)
    assert loaded_features(make_config(data, max_missing_fraction=fraction), 0) == ["Age", "BMI"]
    data.loc[rows[n_missing], "BMI"] = np.nan
    assert loaded_features(make_config(data, max_missing_fraction=fraction), 0) == ["Age"]


def test_missingness_check_matches_centralized_run(data, make_config):
    data.loc[data.index[::2], "BMI"] = np.nan
    config = make_config(data, num_clients=1, centralized=True, centralized_num_partitions=3)
    assert loaded_features(config, 0) == ["Age"]


def test_missingness_check_errors(data, make_config):
    with pytest.raises(ValueError, match="between 0 and 1"):
        load_dataset(make_config(data, max_missing_fraction=25), 0)
    data["BMI"] = np.nan
    with pytest.raises(ValueError, match="column name"):
        load_dataset(make_config(data, parititon_by_attribute=0), 0)
    data["Age"] = np.nan
    with pytest.raises(ValueError, match="All features"):
        load_dataset(make_config(data), 0)


METHODS = ["reference", "equal_aggregate", "weighted_aggregate"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("absent_center", CENTERS)
def test_feature_absent_at_one_center(data, make_config, method, absent_center):
    data["Smoker"] = np.random.default_rng(1).choice(["no", "yes"], N_ROWS, p=[0.8, 0.2])
    absent = data["center_id"] == absent_center
    data.loc[absent, ["BMI", "Smoker"]] = None
    config = make_config(data, max_missing_fraction=None, data_preprocessing_method=method)
    for client_id, center in enumerate(CENTERS):
        for X, _ in load_dataset(config, client_id):
            assert np.isfinite(X.to_numpy(dtype=float)).all()
            # Imputed with a single global value where absent, real values elsewhere
            assert (X["BMI"].nunique() == 1) == (center == absent_center)
            assert (X["Smoker"].nunique() == 1) == (center == absent_center)
            if center == absent_center:
                assert abs(X["BMI"].iloc[0]) < 0.5  # close to the global mean
                assert X["Smoker"].iloc[0] < 0  # "no", the most frequent category


def test_numeric_imputation_uses_mean_of_all_centers():
    centers = [pd.DataFrame({"x": [0.0, 0.0, 9.0, np.nan]}), pd.DataFrame({"x": [5.0, 5.0, 5.0, 5.0]})]
    target = pd.Series([0, 1, 0, 1])
    params = [datasets.calculate_preprocessing_params(X, target) for X in centers]
    assert params[0]["imputation"]["x"] == 3.0
    assert datasets.aggregate_preprocessing_params(params, [4, 4])["imputation"]["x"] == 4.0


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("overrides", [{}, {"n_features": 1, "feature_selection_method": "f_classif"}])
def test_statistics_ignore_test_rows(data, make_config, method, overrides):
    overrides = {"data_preprocessing_method": method, **overrides}
    config = make_config(data, **overrides)
    rows = train_rows(data, config)
    before = [load_dataset(config, i)[0][0] for i in range(3)]
    held_out = data.index.difference(rows)
    data.loc[held_out, "BMI"] = 1000 * data.loc[held_out, "Outcome"]
    config = make_config(data, **overrides)
    for i in range(3):
        pd.testing.assert_frame_equal(load_dataset(config, i)[0][0], before[i])
