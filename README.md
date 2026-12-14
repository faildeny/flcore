# FLCore
Federated Learning benchmark of classical machine learning models.

![Continuous integration](https://github.com/faildeny/flcore/actions/workflows/python-ci.yml/badge.svg)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Contributions welcome](https://img.shields.io/badge/Contributions-welcome-brightgreen.svg)](#)

## 📊 Available federated models
| Model | Aggregation method | Alias | Link |
|---|---|---|---|
|Logistic regression| FedAvg, FedProx, FedNova | `logistic_regression` |[flower.dev/docs/framework/quickstart-scikitlearn.html](https://flower.dev/docs/framework/quickstart-scikitlearn.html)|
|Elastic Net| FedAvg, FedProx, FedNova |`elastic_net` | [flower.dev/docs/framework/quickstart-scikitlearn.html](https://flower.dev/docs/framework/quickstart-scikitlearn.html) |
|LSVC| FedAvg, FedProx, FedNova |`lsvc` | [flower.dev/docs/framework/quickstart-scikitlearn.html](https://flower.dev/docs/framework/quickstart-scikitlearn.html) |
|Random Forest| Custom |`random_forest` | [Random Forest Based on Federated Learning for Intrusion Detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11) |
|Balanced Random Forest| Custom |`balanced_random_forest` | [Random Forest Based on Federated Learning for Intrusion Detection](https://link.springer.com/chapter/10.1007/978-3-031-08333-4_11) |
|XGBoost| FedXgbagging |`xgb` |Derived from Flower's implementation [https://github.com/flwrlabs/flower/tree/main/examples/xgboost-comprehensive](https://github.com/flwrlabs/flower/tree/main/examples/xgboost-comprehensive) and upgraded with client adapted learning rate for stable training |
|XGBoost| FedXgbNnAvg |`xgblr` |[Gradient-less Federated Gradient Boosting Trees with Learnable Learning Rates](https://arxiv.org/abs/2304.07537)|
|Deep Learning | FedAvg |`nn` |[https://flower.dev/docs/framework/tutorial-quickstart-pytorch.html](https://flower.dev/docs/framework/tutorial-quickstart-pytorch.html)|

#### Aggregation strategies for linear models
Linear models (`logistic_regression`, `elastic_net`, `lsvc`) support three strategies, selected with `strategy` in `config.yaml`:
 - `FedAvg` (default): weighted average of client weights.
 - `FedProx` ([Federated Optimization in Heterogeneous Networks](https://arxiv.org/abs/1812.06127)): after every local epoch each client pulls its weights towards the global ones, with strength `fedprox_mu`.
 - `FedNova` ([Tackling the Objective Inconsistency Problem in Heterogeneous Federated Optimization](https://arxiv.org/abs/2007.07481)): the server normalizes each client's update by its number of local steps. It cannot be combined with weight smoothing.

```yaml
strategy: "FedProx"   # FedAvg | FedProx | FedNova
fedprox_mu: 0.02      # FedProx only
local_epochs: 5       # local epochs per round (1 = original behaviour)
```


## 🚀 Quickstart
Install necessary dependencies:
```
pip install -r requirements.txt
```
For lightweight, non-GPU setting consider using:
```
pip install -r requirements_cpu.txt
```
To start a federated training run:
```
python run.py
```
it will automatically start a server and a set of client processes defined in `config.yaml`

### Step by step
Also, you can do it manually by running:
```
python server.py
```
And then, preferably in a separate shell window for clean output, start clients with their corresponding ids:
```
python client.py 1
```
```
python client.py 2
```

## ⚙️ Configuration file
The federated training parameters are defined in ```config.yaml```
The most important parameters are:
 - `num_clients` (number of clients needed in a federated training)
 - `num_rounds` (number of training rounds)
 - `model` (machine learning model with it's federated implementation)
 - `strategy` (linear models only: `FedAvg`, `FedProx` or `FedNova`; see `fedprox_mu` and `local_epochs`)

 ## 📊 Benchmarking mode
 Use the `benchmark.py` script for batch benchmarking of all models under same experimental conditions. First, set the array of experiment conditions on top of the script.

 ```
# Number of Clients ablation experiment
experiment_name = "num_clients_ablation"
benchmark_dir = "benchmark_results"
model_names = [
    "logistic_regression",
    "elastic_net",
    "lsvc",
    "random_forest",
    "balanced_random_forest",
    "xgb"
    ]
datasets = ["diabetes"]
num_clients = [1,3,5,10,20,50]
dirichlet_alpha = [0.5, None]
```

After setting the parameters, run the script:
```
python benchmark.py
```
It will run all configurations of parameters and save the results for each model.

 ## 📦 Custom dataset support

### CSV files
Any tabular dataset stored as a single CSV file can be used without writing code. Set `dataset: csv` in `config.yaml` and point to the file:

```yaml
dataset: csv

# Custom CSV dataset options (used when dataset: csv)
csv_path: /absolute/path/to/data.csv  # overrides data_path
target_name: Outcome
feature_names: [Age, BMI, Cholesterol]
center_id_name: center_id
```

 - `csv_path` – full path to the CSV file. If omitted, `data_path` is used. If the path is a directory, also set `csv_filename` to the name of the file inside it.
 - `target_name` (required) – name of the column with the prediction target.
 - `feature_names` – list of columns to use as features (a comma-separated string also works). Leave it empty or remove it to use every column except the target and the center column.
 - `center_id_name` – name of the column that assigns rows to clients (default: `center_id`).

The CSV must have a header row with the column names. Rows are distributed to clients in one of two ways:

 - **With a `center_id` column**: each client loads only the rows of its own center. Values can be numbers or names; they are sorted and assigned to clients `0, 1, 2, ...`. Set `num_clients` to the number of centers: a higher value raises an error, a lower one leaves the last centers without a client.
 - **Without a `center_id` column**: the rows are split across `num_clients` simulated centers, as for the `diabetes` dataset. Use `dirichlet_alpha` to control the split (lower is more heterogeneous, `Null` is IID) or `parititon_by_attribute` to skew it by a feature instead of the target.

```csv
center_id,Age,BMI,Cholesterol,Outcome
hospital_a,63,27.1,233,1
hospital_b,41,24.8,204,0
```

In both cases the data is then preprocessed according to the options in `config.yaml`, as for the built-in datasets.

#### Minimal example
A small CSV dataset and its configuration are provided in [`examples/csv_dataset`](examples/csv_dataset):

 - `data.csv` – 300 synthetic patients from three hospitals (150, 90 and 60 rows), with the columns `center_id`, `Age`, `Sex`, `BMI`, `Cholesterol` (with a few missing values) and the binary target `Outcome`. The data are randomly generated and have no clinical meaning.
 - `config.yaml` – trains a federated logistic regression with one client per hospital.

After installing the dependencies (see [Quickstart](#-quickstart)), run from the root of the repository:
```
python run.py examples/csv_dataset/config.yaml
```
This starts the server and the three clients, and finishes in under a minute on a CPU. The log shows which center is assigned to each client:
```
Client 0: center 'hospital_a' (150 rows)
Client 1: center 'hospital_b' (90 rows)
Client 2: center 'hospital_c' (60 rows)
```
The results are saved in `logs/csv_example`: `metrics.txt` (summary of all metrics), `per_center_results.csv` (metrics of each center) and `predictions.csv` (test set predictions).

To use your own data, copy `config.yaml`, change `csv_path`, `target_name`, `feature_names`, `center_id_name` and `num_clients`, and pass the new file to `run.py`. To train a different model, change `model` (for `random_forest` and `balanced_random_forest`, also set `num_rounds: 1`).

#### Missing values
Features with too many missing values are excluded before imputation. The limit is set by `max_missing_fraction` (default in `config.yaml`: `0.25`, i.e. more than 25% missing across the combined training partitions of all clients); set it to `Null` to keep all features. Only empty or `NaN` cells count as missing, not placeholder values such as `0` or `-1`.

### Custom loading method
For datasets that need custom parsing, add a loading method in the `datasets.py` file and a corresponding entry in the `load_dataset()` method.

#### Loading method
 ```python
 XY = Tuple[np.ndarray, np.ndarray]
 Dataset = Tuple[XY, XY]

 def load_my_dataset(data_path, center_id=None) -> Dataset:
 ```

 #### Note
 It is important to note that each client can only use it's subset of data corresponding to it's institution. When deployed in a real federated setting,
 each client will access the available data through the provided `data_path` in `config.yaml` file. To enable this behaviour in simulated setting,
 a dataset loading method should accept `center_id` argument in order to load only a specific part of a dataset and simulate distributed data scheme.


## 📈 Model performance

General performance comparison between all implemented models on three datasets.

![General model performance comparison](assets/table_general.png)

### 🧩 Data fragmentation ablation
 Models behaviour under different data fragmentation strategies (`dirichlet_alpha: 0.5`) and number of clients (`num_clients`) from 1-50 on public Diabetes dataset.

![Distribution ablation across fragmentation settings](assets/distrib_ablation.png)

### ⚖️ Fairness analysis example
Sample comparison of how distribution strategies affect fairness metrics based on the selected `config` attribute:

`parititon_by_attribute: 'Sex'`

![Fairness EOD comparison by distribution strategy](assets/fairness_eod.png)


 ## 🤝 Contributing
 To add a new model to the framework two methods need to be implemented:
 #### For server side:

 ```python
 def get_server_and_strategy(config, data = None) -> Tuple[Optional[flwr.server.Server], flwr.server.strategy.Strategy]:
 ```
 which returns Flower Server object (optional) and Flower Strategy object.

#### For client side:

 ```python
 def get_client(config, data) -> flwr.client.Client:
 ```
 This method should return the initialized client with data loaded specifically for this data center.

#### Contribution steps
After implementing the necessary methods follow the remaining steps:
1. Create a new branch in `flcore` repository
2. Copy your model package to `flcore/models` directory
3. Add cases for the new model in `server_selector.py` and `client_selector.py` modules in `flcore/` directory
4. Add the model to the available models table in `README.md` file
5. Open a Pull Request and wait for review
