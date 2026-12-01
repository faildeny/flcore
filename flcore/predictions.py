import glob
import os
import pickle

import numpy as np
import pandas as pd

_state = {"local": None, "fed": {}}


def log_scores(config, client_id, setting, y_score, server_round=None, threshold=0.5):
    """Called by a client: store test-set scores and thresholded labels of the local-only or federated model (per server round)."""
    y_score = np.asarray(y_score)
    y_score = (y_score[:, 1] if y_score.ndim == 2 and y_score.shape[1] == 2 else y_score).ravel()
    # Same convention as torchmetrics: scores outside [0, 1] are treated as logits
    probs = 1 / (1 + np.exp(-y_score)) if (y_score.min() < 0 or y_score.max() > 1) else y_score
    entry = (y_score, (probs >= threshold).astype(int))
    if setting == "local":
        _state["local"] = entry
    else:
        _state["fed"][server_round] = entry
    # Imported here to avoid a circular import (datasets -> xgblr.client -> predictions)
    import flcore.datasets as datasets

    _state["meta"] = dict(datasets.test_meta)
    directory = os.path.join(config["experiment"]["log_path"], config["experiment"]["name"], "predictions")
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"client_{client_id}.pkl"), "wb") as f:
        pickle.dump(_state, f)


def write_predictions(experiment_dir, best_round, config):
    """Called by the server: collect test predictions of the local and best federated model of all clients."""
    frames = []
    for path in sorted(glob.glob(os.path.join(experiment_dir, "predictions", "client_*.pkl"))):
        client_id = int(os.path.basename(path)[len("client_"):-len(".pkl")])
        with open(path, "rb") as f:
            state = pickle.load(f)
        for setting, entry in (("local", state["local"]), ("fed", state["fed"].get(best_round))):
            if entry is not None:
                frames.append(pd.DataFrame({
                    "seed": config["seed"], "center": client_id, **state["meta"],
                    "model": config["model"], "setting": setting, "y_score": entry[0], "y_pred": entry[1],
                }))
    columns = ["seed", "patient_id", "center", "sex", "y_true", "model", "setting", "y_score", "y_pred"]
    pd.concat(frames)[columns].to_csv(os.path.join(experiment_dir, "predictions.csv"), index=False)
