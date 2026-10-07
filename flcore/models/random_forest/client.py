import time
import warnings

import flwr as fl
from flwr.common import (Code, EvaluateIns, EvaluateRes, FitIns, FitRes,
                         GetParametersIns, GetParametersRes, Status)
from sklearn.metrics import log_loss

import flcore.datasets as datasets
import flcore.models.random_forest.utils as utils
from flcore.metrics import calculate_metrics, find_best_threshold
from flcore.predictions import log_scores
from flcore.serialization_funs import deserialize_RF, serialize_RF


# Define Flower client
class MnistClient(fl.client.Client):
    def __init__(self, data,client_id,config):
        self.client_id = client_id
        self.config = config
        n_folds_out= config['num_rounds']
        # Load data
        (self.X_train, self.y_train), (self.X_test, self.y_test) = data
        self.splits_nested  = datasets.split_partitions(n_folds_out,0.2, config['seed'], self.X_train, self.y_train)
        self.bal_RF = True if config['model'] == 'balanced_random_forest' else False
        self.model = utils.get_model(self.bal_RF, config['random_forest']['tree_num'])
        self.round_time = 0
        self.tree_num = config['random_forest']['tree_num']
        self.first_round = True
        self.fairness_attribute = config.get("parititon_by_attribute", None)
        if self.fairness_attribute is None:
            self.fairness_attribute = config.get("partition_by_attribute", None)
        self.fairness_attributes = (
            [self.fairness_attribute] if self.fairness_attribute is not None else None
        )
        # Setting initial parameters, akin to model.compile for keras models
        utils.set_initial_params_client(self.model,self.X_train, self.y_train)

    def _get_fairness_kwargs(self, X_subset):
        if self.fairness_attributes is None:
            return {}
        return {"X": X_subset, "fairness_attributes": self.fairness_attributes}

    def get_parameters(self, ins: GetParametersIns):  # , config type: ignore
        params = utils.get_model_parameters(self.model)

        #Serialize to send it to server
        #It is forced to send an bytesIO
        parameters_to_ndarrays_final = serialize_RF(params)

        # Build and return response 
        status = Status(code=Code.OK, message="Success")
        return GetParametersRes(
            status=status,
            parameters=parameters_to_ndarrays_final,
        )

    def fit(self, ins: FitIns):  # , parameters, config type: ignore
        parameters = ins.parameters
        #Deserialize to get the real parameters
        parameters = deserialize_RF(parameters)
        utils.set_model_params(self.model, parameters)
        # Ignore convergence failure due to low local epochs
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            train_idx, val_idx = next(self.splits_nested)
            self.X_train_2 = self.X_train.iloc[train_idx, :]
            self.X_val = self.X_train.iloc[val_idx,:]
            self.y_train_2 = self.y_train.iloc[train_idx]
            self.y_val = self.y_train.iloc[val_idx]
            #To implement the center dropout, we need the execution time
            start_time = time.time()
            self.model.fit(self.X_train_2, self.y_train_2)
            elapsed_time = (time.time() - start_time)
            y_pred_proba = self.model.predict_proba(self.X_val)
            metrics = calculate_metrics(
                self.y_val,
                y_pred_proba,
                **self._get_fairness_kwargs(self.X_val),
            )
            
            metrics["running_time"] = elapsed_time
            self.round_time = elapsed_time

        print(f"Training finished for round {ins.config['server_round']}")

        if self.first_round:
            local_model = utils.get_model(self.bal_RF, self.tree_num)
            # utils.set_initial_params(local_model,self.n_features)
            local_model.fit(self.X_train_2, self.y_train_2)
            
            y_pred_proba = self.model.predict_proba(self.X_val)
            best_threshold = find_best_threshold(self.y_val, y_pred_proba, metric="balanced_accuracy")
            
            y_pred_proba = local_model.predict_proba(self.X_test)
            local_threshold = find_best_threshold(self.y_val, local_model.predict_proba(self.X_val), metric="balanced_accuracy")
            log_scores(self.config, self.client_id, "local", y_pred_proba, threshold=local_threshold)
            local_metrics = calculate_metrics(
                self.y_test,
                y_pred_proba,
                threshold=best_threshold,
                **self._get_fairness_kwargs(self.X_test),
            )
            #Add 'local' to the metrics to identify them
            local_metrics = {f"local {key}": local_metrics[key] for key in local_metrics}
            metrics.update(local_metrics)
            self.first_round = False
        
        metrics["client_id"] = self.client_id

        # Serialize to send it to the server
        params = utils.get_model_parameters(self.model)
        parameters_updated = serialize_RF(params)

        # Build and return response
        status = Status(code=Code.OK, message="Success")
        return FitRes(
            status=status,
            parameters=parameters_updated,
            num_examples=len(self.X_train),
            metrics=metrics,
        )
        

    def evaluate(self, ins: EvaluateIns):  # , parameters, config type: ignore
        parameters = ins.parameters
        #Deserialize to get the real parameters
        parameters = deserialize_RF(parameters)
        utils.set_model_params(self.model, parameters)
        # Get threshold based on validation set
        y_pred_proba = self.model.predict_proba(self.X_val)
        best_threshold = find_best_threshold(self.y_val, y_pred_proba, metric="balanced_accuracy")
        # Get validation metrics
        val_metrics = calculate_metrics(
            self.y_val,
            y_pred_proba,
            threshold=best_threshold,
            **self._get_fairness_kwargs(self.X_val),
        )
        val_metrics = {f"val {key}": val_metrics[key] for key in val_metrics}

        y_pred_prob = self.model.predict_proba(self.X_test)
        log_scores(self.config, self.client_id, "fed", y_pred_prob, ins.config.get("server_round"), best_threshold)
        loss = log_loss(self.y_test, y_pred_prob)
        # accuracy,specificity,sensitivity,balanced_accuracy, precision, F1_score = \
        # measurements_metrics(self.model,self.X_test, self.y_test)
        # y_pred = self.model.predict(self.X_test)
        metrics = calculate_metrics(
            self.y_test,
            y_pred_prob,
            threshold=best_threshold,
            **self._get_fairness_kwargs(self.X_test),
        )
        metrics.update(val_metrics)
        metrics["round_time [s]"] = self.round_time
        metrics["client_id"] = self.client_id
        # print(f"Accuracy client in evaluate:  {accuracy}")
        # print(f"Sensitivity client in evaluate:  {sensitivity}")
        # print(f"Specificity client in evaluate:  {specificity}")
        # print(f"Balanced_accuracy in evaluate:  {balanced_accuracy}")
        # print(f"precision in evaluate:  {precision}")
        # print(f"F1_score in evaluate:  {F1_score}")

        # Serialize to send it to the server
        #params = get_model_parameters(model)
        #parameters_updated = serialize_RF(params)
        # Build and return response
        status = Status(code=Code.OK, message="Success")
        return EvaluateRes(
            status=status,
            loss=float(loss),
            num_examples=len(self.X_test),
            metrics=metrics,
        )


def get_client(config,data,client_id) -> fl.client.Client:
    return MnistClient(data,client_id,config)
    # # Start Flower client
    # fl.client.start_numpy_client(server_address="0.0.0.0:8080", client=MnistClient())
