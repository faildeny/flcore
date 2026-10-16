from typing import List, Tuple, Union

import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier

XY = Tuple[np.ndarray, np.ndarray]
Dataset = Tuple[XY, XY]
LinearMLParams = Union[XY, Tuple[np.ndarray]]
LinearClassifier = Union[LogisticRegression, SGDClassifier]
XYList = List[XY]


def get_model(model_name, config, local=False):

    # Adjust learning rate for SGDClassifier based on config
    eta = config["learning_rate"]

    if local:
        max_iter = 1000
    else:
        max_iter = 1
        # Centralized baseline runs with one client but keeps the federated counterpart's step size
        eta = eta / (config.get("centralized_num_partitions") or config["num_clients"])

    match model_name:
        case "lsvc":
            #Linear classifiers (SVM, logistic regression, etc.) with SGD training.
            #If we use hinge, it implements SVM
            model = SGDClassifier(
            max_iter=max_iter,
            n_iter_no_change=1000,
            average=True,
            # random_state=42,
            class_weight= "balanced",
            learning_rate="constant",
            eta0=eta,
            warm_start=True,
            fit_intercept=True,
            loss="hinge",
            # learning_rate='optimal'
        )
        case "logistic_regression":
            # Logistic regression trained with SGD (log loss + L2), so that it shares the
            # per-sample optimizer of lsvc/elastic_net and the local-step semantics of FedNova
            model = SGDClassifier(
            max_iter=max_iter,
            n_iter_no_change=1000,
            average=True,
            class_weight="balanced",
            learning_rate="constant",
            eta0=eta,
            warm_start=True,
            fit_intercept=True,
            loss="log_loss",
            penalty="l2",
        )
        case "elastic_net":
            model = SGDClassifier(
            max_iter=max_iter,
            n_iter_no_change=1000,
            average=True,
            # random_state=42,
            class_weight="balanced",
            learning_rate="constant",
            eta0=eta,
            warm_start=True,
            fit_intercept=True,
            loss="log_loss",
            penalty="elasticnet",
            l1_ratio=0.5,
        )

    
    return model

def get_model_parameters(model: LinearClassifier) -> LinearMLParams:
    """Returns the paramters of a sklearn LogisticRegression model."""
    if model.fit_intercept:
        params = [
            model.coef_,
            model.intercept_,
            #For feature selection
            # model.features.astype(bool)
        ]
    else:
        params = [
            model.coef_,
        ]
    return params


def set_model_params(
    model: LinearClassifier, params: LinearMLParams
) -> LinearClassifier:
    """Sets the parameters of a sklean LogisticRegression model."""
    model.coef_ = params[0]
    if model.fit_intercept:
        model.intercept_ = params[1]
    #For feature selection
    # model.features = params[2].astype(bool)  
    return model


def set_initial_params(model: LinearClassifier, data):
    """Sets initial parameters as zeros Required since model params are
    uninitialized until model.fit is called.
    But server asks for initial parameters from clients at launch. Refer
    to sklearn.linear_model.LogisticRegression documentation for more
    information.
    """    
    n_classes = 2  # MNIST has 10 classes
    #n_features = 9  # Number of features in dataset

    model.fit(data[0], data[1])
    model.classes_ = np.array([i for i in range(n_classes)])

    # if(isinstance(model,SGDClassifier)==True):
    #     model.coef_ = np.zeros((1, n_features))
    #     if model.fit_intercept:
    #         model.intercept_ = 0 
    # else:
    #     model.coef_ = np.zeros((n_classes, n_features))
    #     if model.fit_intercept:
    #         model.intercept_ = np.zeros((n_classes,))


#Evaluate in the aggregations evaluation with
#the client using client data and combine
#all the metrics of the clients
def evaluate_metrics_aggregation_fn(eval_metrics):
    print(eval_metrics[0][1].keys())
    keys_names = eval_metrics[0][1].keys()
    keys_names = list(keys_names)

    metrics ={}
    
    for kn in keys_names:
        results = [ evaluate_res[kn] for _, evaluate_res in eval_metrics]
        metrics[kn] = np.mean(results)
        #print(f"Metric {kn} in aggregation evaluate: {metrics[kn]}\n")

    # filename = 'server_results.txt'
    # with open(
    # filename,
    # "a",
    # ) as f:
    #     f.write(f"Accuracy: {metrics['accuracy']} \n")
    #     f.write(f"Sensitivity: {metrics['sensitivity']} \n")
    #     f.write(f"Specificity: {metrics['specificity']} \n")

    return metrics
        
