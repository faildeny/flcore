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
