import copy
import logging
import socket
import subprocess
import sys

import pytest
import yaml

# Set the logging level depending on the level of detail you would like to have in the logs while running the tests.
LOGGING_LEVEL = logging.INFO  # WARNING  # logging.INFO

model_names = [
   "logistic_regression",
   "elastic_net",
   "lsvc",
    "random_forest",
    "balanced_random_forest",
    "xgb"
    ]

datasets = [
    "kaggle_hf",
    # "diabetes",
    ]

def get_free_port():
    # Each test gets its own port so that tests can run in parallel (pytest -n auto)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("localhost", 0))
        return sock.getsockname()[1]

class TestFLCoreModels:
    def setup_class(self):
        with open("config.yaml", "r") as f:
            self.config = yaml.safe_load(f)

        self.config["num_clients"] = 3
        self.config["num_rounds"] = 2

        # To speed up tests, reduce number of trees in xgboost and random forest
        self.config["random_forest"]["tree_num"] = 5
        self.config["xgblr"]["tree_num"] = 5
        self.config["xgblr"]["num_iterations"] = 2

        self.config["xgb"]["tree_num"] = 5
    

    @pytest.mark.parametrize(
        "model_name",
        model_names,
    )
    @pytest.mark.parametrize(
        "dataset_name",
        datasets,
    )
    def test_get_model_client(
        self, model_name, dataset_name
    ):
        self.config["model"] = model_name
        self.config['data_path'] = 'dataset/'
        self.config["dataset"] = dataset_name
        
        from flcore.client_selector import get_model_client
        from flcore.datasets import load_dataset
        data = load_dataset(self.config, 2)

        client = get_model_client(self.config, data, 2)

        assert client is not None


    @pytest.mark.parametrize(
        "model_name",
        model_names,
    )
    @pytest.mark.parametrize(
        "dataset_name",
        datasets,
    )
    def test_run(self, model_name, dataset_name, tmp_path):
        config = copy.deepcopy(self.config)
        config["model"] = model_name
        config["dataset"] = dataset_name
        config["experiment"]["name"] = f"test_{model_name}_{dataset_name}"
        self.run_experiment(config, tmp_path)

    def test_run_csv_example(self, tmp_path):
        with open("examples/csv_dataset/config.yaml", "r") as f:
            config = yaml.safe_load(f)
        self.run_experiment(config, tmp_path)
        results_dir = tmp_path / "logs" / config["experiment"]["name"]
        for file_name in ["metrics.txt", "per_center_results.csv", "predictions.csv"]:
            assert (results_dir / file_name).exists()

    def run_experiment(self, config, tmp_path):
        config["local_port"] = get_free_port()
        config["experiment"]["log_path"] = str(tmp_path / "logs")

        config_path = tmp_path / "test_config.yaml"
        with open(config_path, "w") as f:
            yaml.dump(config, f)

        log_path = tmp_path / "run.log"
        with open(log_path, "w") as run_log:
            run_process = subprocess.Popen(
                [sys.executable, "run.py", str(config_path)],
                stdout=run_log,
                stderr=subprocess.STDOUT,
            )
            try:
                run_process.wait(timeout=180)
            except subprocess.TimeoutExpired:
                run_process.kill()
                run_process.wait()

        print(log_path.read_text())

        assert run_process.returncode == 0
