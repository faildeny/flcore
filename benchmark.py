import os
import subprocess
import sys
import time
from itertools import product

import yaml

data_normalization = ["global"]
n_features = [None]

# ablation_factors: list of (factor_name, config_overrides) tuples applied on top of
# every other parameter combination below. Each factor's overrides are applied on top
# of a reset of the ablation-only keys, so factors never leak into one another.
# Default: a single no-op factor, i.e. no change to existing experiments' behavior.
ablation_factors = [("default", {})]

# centralized: if True, every run trains a single model on the pooled data of the
# num_clients centers (one client). The partitioning, train/test splits and preprocessing
# are identical to the federated run with the same num_clients/dirichlet_alpha, so the
# test sets are directly comparable.
centralized = False

# # Number of Clients ablation experiment
# experiment_name = "num_clients_ablation"
# benchmark_dir = "benchmark_results"
# model_names = [
#     "logistic_regression",
#     "elastic_net",
#     "lsvc",
#     "random_forest",
#     "balanced_random_forest",
#     "xgb"
#     ]
# datasets = ["diabetes"]
# num_clients = [1,3,5,10,20,50]
# dirichlet_alpha = [0.7, None]

# # General benchmark experiment
# experiment_name = "general"
# benchmark_dir = "benchmark_results_general_local_fixed"
# model_names = [
#    "logistic_regression",
# #    "elastic_net",
# #    "lsvc",
#     # "random_forest",
#     "balanced_random_forest",
#     "xgb"
#     ]
# datasets = ["kaggle_hf", "diabetes", "ukbb_cvd"]
# # datasets = ["ukbb_cvd"]
# num_clients = [10]
# dirichlet_alpha = [0.7]
# data_normalization = ["global"]
# n_features = [None]

# Fairness benchmark experiment
# experiment_name = "fairness"
# benchmark_dir = "benchmark_results_fairness_10_clients"
# model_names = [
# #    "logistic_regression",
# #    "elastic_net",
# #    "lsvc",
#     # "random_forest",
#     # "balanced_random_forest",
#     "xgb"
#     ]
# datasets = ["diabetes"]
# num_clients = [10]
# dirichlet_alpha = [0.7, None]

# # Centralized baseline of the general benchmark (all models, all datasets)
# experiment_name = "general_centralized"
# benchmark_dir = "flcore_logs/benchmark_results_general_centralized"
# centralized = True
# model_names = [
#     "logistic_regression",
#     "elastic_net",
#     "lsvc",
#     "random_forest",
#     "balanced_random_forest",
#     "xgb"
#     ]
# datasets = ["kaggle_hf", "diabetes", "ukbb_cvd"]
# num_clients = [10]  # number of centers of the federated counterpart (partitioning only)
# dirichlet_alpha = [0.7]

# FedProx / FedNova benchmark (linear models only; tree models do not participate).
# FedAvg is included as the baseline; all strategies use the same local epochs
# (1 per round, as in the general benchmark).
# experiment_name = "strategies"
# benchmark_dir = "flcore_logs/benchmark_results_strategies"
# model_names = [
#     "logistic_regression",
#     "elastic_net",
#     "lsvc",
#     ]
# datasets = ["kaggle_hf", "diabetes", "ukbb_cvd"]
# num_clients = [10]
# dirichlet_alpha = [0.7]
# local_epochs = 1
# ablation_factors = [
#     ("fedavg", {"strategy": "FedAvg", "local_epochs": local_epochs}),
#     ("fedprox_mu0.02", {"strategy": "FedProx", "fedprox_mu": 0.02, "local_epochs": local_epochs}),
#     ("fedprox_mu0.1", {"strategy": "FedProx", "fedprox_mu": 0.1, "local_epochs": local_epochs}),
#     ("fednova", {"strategy": "FedNova", "local_epochs": local_epochs}),
# ]

# E3: One-factor-at-a-time controlled study on UKB (Reviewer 4)
# Keeps the real 20 UKB centers fixed and varies one factor at a time against the
# full-UKB baseline, to test claims like "XGB is suited to low prevalence / high
# dimensionality / large data".
experiment_name = "ukb_ablation"
benchmark_dir = "flcore_logs/benchmark_results_ukb_ablation_features"
model_names = [
    "logistic_regression",
    "elastic_net",
    "lsvc",
    "random_forest",
    "balanced_random_forest",
    "xgb"
    ]
datasets = ["ukbb_cvd"]
num_clients = [20]  # real centers; forced to 20 for ukbb_cvd below regardless
dirichlet_alpha = [None]  # unused: ukbb_cvd always partitions by its real centers
ablation_factors = [
    # Dimensionality: random feature subsets, 45 -> 21 and 13 (matches Diabetes and Heart
    # Disease) -- "XGB suited to high-dimensional data". Baseline (all features) is run
    # separately in the general benchmark.
    ("dim_21_features", {"n_features": 21, "feature_selection_method": "random"}),
    ("dim_13_features", {"n_features": 13, "feature_selection_method": "random"}),
    # Prevalence: subsample negatives to ~14% (matches Diabetes) -- "XGB suited to low prevalence"
    # ("prevalence_14pct", {"target_prevalence": 0.14}),
    # Sample size: subsample to ~10% of patients -- "XGB suited to large data"
    # ("sample_size_10pct", {"sample_size_fraction": 0.10}),
]


data_normalization = ["global"]
n_features = [None]

os.makedirs(benchmark_dir, exist_ok=True)

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)


config_path = os.path.join(benchmark_dir, "config.yaml")
log_file_path = os.path.join(benchmark_dir, "run_log.txt")

with open(config_path, "w") as f:
    yaml.dump(config, f)

config['data_path'] = 'dataset/'
config['experiment']['log_path'] = benchmark_dir

if "fairness" in experiment_name:
    config['parititon_by_attribute'] = "Sex"
else:
    config['parititon_by_attribute'] = None

start_time = time.time()

# Ablation-only keys get reset before each factor's overrides are applied, so a factor
# from one iteration (e.g. target_prevalence) never leaks into the next (e.g. baseline).
ablation_reset = {
    "target_prevalence": None,
    "sample_size_fraction": None,
    "feature_selection_method": "mutual_info",
    # Strategy keys fall back to config.yaml's values unless a factor overrides them
    "strategy": config.get("strategy", "FedAvg"),
    "fedprox_mu": config.get("fedprox_mu", 0.02),
    "local_epochs": config.get("local_epochs", 1),
}

# Flatten the nested loops into a single iterator
parameters = product(datasets, num_clients, dirichlet_alpha, model_names, data_normalization, n_features, ablation_factors)

try:
    for ds_name, n_client, alpha, m_name, norm, n_feat, (factor_name, factor_overrides) in parameters:
        print(f"Running benchmark: {ds_name}, {m_name}, clients: {n_client}, alpha: {alpha}, normalization: {norm}, features: {n_feat}, factor: {factor_name}")

        if "kaggle_hf" in ds_name: n_client = 4
        if "ukbb_cvd" in ds_name: n_client = 20
        # if "diabetes" in ds_name: n_client = 10
        if "forest" in m_name:
            config['num_rounds'] = 1
        elif "xgb" in m_name:
            config['num_rounds'] = 60
        else:
            config['num_rounds'] = 60
        # Update config dictionary
        config.update({
            'model': m_name,
            'dataset': ds_name,
            'num_clients': n_client,
            'dirichlet_alpha': alpha,
            'data_normalization': norm,
            'n_features': n_feat
        })
        config.update(ablation_reset)
        if centralized:
            # Partition like the federated run, then pool everything into one client
            config.update({'centralized': True, 'centralized_num_partitions': n_client, 'num_clients': 1})
        else:
            config.update({'centralized': False})
        config.update(factor_overrides)

          # Set number of jobs for parallel processing

        config['experiment']['name'] = f"{experiment_name}_{ds_name}_{m_name}_c{n_client}_a{alpha}_norm{norm}_feat{n_feat}_{factor_name}"

        with open(config_path, "w") as f:
            yaml.dump(config, f)

        # subprocess.run is cleaner for synchronous execution
        # Use a list for the command to avoid shell=True security/cleanup issues
        cmd = f"python repeated.py {config_path} | tee {log_file_path}"
        subprocess.run(cmd, shell=True, check=True)

except KeyboardInterrupt:
    print("\nBenchmark interrupted by user. Exiting...")
    sys.exit(1)


total_time = time.time() - start_time
print("Benchmark experiments finished in", total_time/60, " minutes")
