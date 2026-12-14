import bz2
import json
import os
import pickle
import shutil
import urllib.request
#import torch
from pathlib import Path
from typing import Tuple

import numpy as np
import openml
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (SelectKBest, f_classif,
                                       mutual_info_classif)
from sklearn.model_selection import (KFold, StratifiedShuffleSplit,
                                     train_test_split)
from sklearn.preprocessing import (LabelEncoder, MinMaxScaler, OrdinalEncoder,
                                   StandardScaler)
from sklearn.utils import shuffle
from ucimlrepo import fetch_ucirepo

from flcore.models.xgblr.utils import (TreeDataset, do_fl_partitioning,
                                       get_dataloader)

XY = Tuple[np.ndarray, np.ndarray]
Dataset = Tuple[XY, XY]

class IndexSelector:
    """A fixed-index feature selector with a scikit-learn SelectKBest-like interface."""

    def __init__(self, selected_indices, feature_names, scores_=None):
        self.selected_indices = selected_indices
        self.feature_names = feature_names
        self.scores_ = scores_

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.selected_indices]
        else:
            return X[:, self.selected_indices]

    def get_support(self, indices=False):
        if indices:
            return self.selected_indices
        else:
            mask = np.zeros(len(self.feature_names), dtype=bool)
            mask[self.selected_indices] = True
            return mask

def calculate_preprocessing_params(subset_data, subset_target, n_features=None, feature_selection_method='mutual_info'):
    """
    Calculate preprocessing parameters based on a subset of data (training partition of one center)

    Features without any value in the subset get no imputation, normalization or encoding
    parameters, so that they can be taken from the centers where the feature is available.
    
    Args:
        subset_data: DataFrame containing the subset data
        subset_target: Series containing the target variable
        n_features: Number of features to select (None for all features)
        feature_selection_method: Method for feature selection ('mutual_info', 'f_classif', 'random_forest', 'random')

    Returns:
        dict: Preprocessing parameters (imputation values, mean, std, label_encoders, feature_selector)
    """
    data_copy = subset_data.copy()
    target_copy = subset_target.copy()
    
    # Calculate imputation parameters
    imputation_params = {}
    label_encoders = {}
    
    available_columns = [column for column in data_copy.columns if data_copy[column].notna().any()]

    for column in available_columns:
        # Always reported, also without missing values: other centers may need them
        if pd.api.types.is_numeric_dtype(data_copy[column]):
            imputation_params[column] = data_copy[column].mean()
        else:
            imputation_params[column] = data_copy[column].mode()[0]
        
        # Store label encoders for categorical variables
        if data_copy[column].dtype == 'object':
            le = LabelEncoder()
            # Fit on non-null values only
            non_null_data = data_copy[column].dropna()
            if len(non_null_data) > 0:
                # Add 'unknown' category for unseen labels
                classes = np.append(non_null_data.astype(str).unique(), 'unknown')
                le.fit(classes)
                label_encoders[column] = le
    
    # Calculate normalization parameters for ALL columns (after conversion to numerical)
    numeric_data = data_copy.copy()
    
    # Temporarily convert categorical to numerical for normalization parameter calculation
    for column in numeric_data.columns:
        # Handle missing values temporarily for parameter calculation
        if column in imputation_params:
            numeric_data[column] = numeric_data[column].fillna(imputation_params[column])
        if numeric_data[column].dtype == 'object':
            # Use simple integer encoding for parameter calculation
            numeric_data[column] = pd.Categorical(numeric_data[column]).codes
    
    # Convert all to numeric
    numeric_data = numeric_data.apply(pd.to_numeric, errors='coerce')
    
    # Calculate normalization parameters
    normalization_params = {
        'mean': numeric_data[available_columns].mean().to_dict(),
        'std': numeric_data[available_columns].std().to_dict()
    }
    
    # Handle zero standard deviation
    for col, std_val in normalization_params['std'].items():
        if std_val == 0 or np.isnan(std_val):
            normalization_params['std'][col] = 1.0
    
    # Feature Selection
    feature_selector = None
    selected_features = None
    feature_scores = None
    
    if n_features is not None:
        if n_features < len(numeric_data.columns):
            # Prepare data for feature selection
            X_temp = numeric_data.fillna(numeric_data.median())
            y_temp = target_copy
            
            # Handle any remaining NaN values
            X_temp = X_temp.fillna(0)
            
            if feature_selection_method == 'mutual_info':
                selector = SelectKBest(score_func=mutual_info_classif, k=min(n_features, X_temp.shape[1]))
            elif feature_selection_method == 'f_classif':
                selector = SelectKBest(score_func=f_classif, k=min(n_features, X_temp.shape[1]))
            elif feature_selection_method == 'random_forest':
                # Use Random Forest feature importance
                rf = RandomForestClassifier(n_estimators=100, random_state=42)
                rf.fit(X_temp, y_temp)
                importances = rf.feature_importances_
                indices = np.argsort(importances)[::-1]
                selected_indices = indices[:min(n_features, len(indices))]

                selector = IndexSelector(selected_indices, numeric_data.columns.tolist(), scores_=importances)
                feature_scores = importances
            elif feature_selection_method == 'random':
                # Select a uniformly random subset of features (dimensionality ablation)
                n_cols = numeric_data.shape[1]
                k = min(n_features, n_cols)
                # Dedicated fixed-seed RNG so every center draws the same subset
                selected_indices = np.sort(np.random.RandomState(42).choice(n_cols, size=k, replace=False))

                selector = IndexSelector(selected_indices, numeric_data.columns.tolist())
                feature_scores = None
            else:
                raise ValueError("feature_selection_method must be 'mutual_info', 'f_classif', 'random_forest', or 'random'")

            if feature_selection_method not in ('random_forest', 'random'):
                selector.fit(X_temp, y_temp)
                feature_scores = selector.scores_
            
            feature_selector = selector
            selected_features = numeric_data.columns[selector.get_support()].tolist()
            
            print(f"Feature selection: Selected {len(selected_features)} most informative features")
            if feature_scores is not None:
                # Print top feature scores
                feature_importance = pd.DataFrame({
                    'feature': numeric_data.columns,
                    'score': feature_scores
                }).sort_values('score', ascending=False)
                print("Top 5 features:")
                for i, (_, row) in enumerate(feature_importance.head().iterrows()):
                    print(f"  {i+1}. {row['feature']}: {row['score']:.4f}")
    
    return {
        'imputation': imputation_params,
        'normalization': normalization_params,
        'label_encoders': label_encoders,
        'feature_selector': feature_selector,
        'selected_features': selected_features,
        'n_features': n_features
    }

def apply_preprocessing(subset_data, preprocessing_params, normalization="global"):
    """
    Apply preprocessing to a subset using pre-calculated parameters from reference center
    
    Args:
        subset_data: DataFrame to preprocess
        preprocessing_params: dict from calculate_preprocessing_params
        
    Returns:
        tuple: (preprocessed_data, feature_names)
    """
    data_copy = subset_data.copy()
    
    # Step 1: Handle missing values using reference center parameters
    for column in data_copy.columns:
        if column in preprocessing_params['imputation']:
            missing_mask = data_copy[column].isna()
            if missing_mask.any():
                data_copy.loc[missing_mask, column] = preprocessing_params['imputation'][column]
    
    # Step 2: Convert all features to numerical using reference center label encoders
    for column in data_copy.columns:
        if column in preprocessing_params['label_encoders']:
            le = preprocessing_params['label_encoders'][column]
            # Convert to string and handle unseen labels
            encoded_values = []
            for val in data_copy[column]:
                if pd.isna(val):
                    encoded_values.append(-1)  # Special value for missing
                else:
                    str_val = str(val)
                    if str_val in le.classes_:
                        encoded_values.append(le.transform([str_val])[0])
                    else:
                        # Map unseen labels to 'unknown' class
                        encoded_values.append(le.transform(['unknown'])[0])
            data_copy[column] = encoded_values
        elif data_copy[column].dtype == 'object':
            # Fallback: use categorical codes for any remaining object columns
            data_copy[column] = pd.Categorical(data_copy[column]).codes
    
    # Ensure all data is numerical
    data_copy = data_copy.apply(pd.to_numeric, errors='coerce')
    
    # Step 3: Normalize ALL features using global parameters if enabled
    if normalization == "global":
        normalization_params = preprocessing_params['normalization']
        for column in data_copy.columns:
            if column in normalization_params['mean']:
                mean_val = normalization_params['mean'][column]
                std_val = normalization_params['std'][column]
                data_copy[column] = (data_copy[column] - mean_val) / std_val
        # print("Applied global normalization during preprocessing.")
    elif normalization == "local":
        # Calculate local normalization parameters
        local_mean = data_copy.mean()
        local_std = data_copy.std()
        for column in data_copy.columns:
            mean_val = local_mean[column]
            std_val = local_std[column] if local_std[column] != 0 else 1.0
            data_copy[column] = (data_copy[column] - mean_val) / std_val
        # print("Applied local normalization during preprocessing.")
    elif normalization is not None:
        raise ValueError("Data normalization method must be 'global', 'local', or None")
    
    # Step 4: Apply feature selection if enabled
    if preprocessing_params['feature_selector'] is not None:
        selector = preprocessing_params['feature_selector']
        data_copy = pd.DataFrame(selector.transform(data_copy), 
                               columns=preprocessing_params['selected_features'])
    elif preprocessing_params.get('selected_features'):
        # Aggregated parameters carry only the selected feature names (no selector object)
        data_copy = data_copy[preprocessing_params['selected_features']].copy()
    
    return data_copy, data_copy.columns.tolist()

def partition_data_dirichlet(labels, num_centers, alpha=1.0, min_samples_per_class=10):
    """
    Partition data among centers using Dirichlet distribution
    
    Args:
        labels: Array of class labels
        num_centers: Number of centers to partition into
        alpha: Dirichlet concentration parameter
        min_samples_per_class: Minimum number of samples per class per center
    """
    unique_labels = np.unique(labels)
    n_samples = len(labels)
    n_classes = len(unique_labels)

    if not alpha:
        alpha = -1.0

    if alpha <= 0:
        # IID partitioning
        shuffled_indices = np.random.permutation(n_samples)
        center_indices = np.array_split(shuffled_indices, num_centers)
        center_indices = [indices.tolist() for indices in center_indices]
        # check lengths of each center
        center_lengths = [len(indices) for indices in center_indices]
        return center_indices
    
    # Create assignment matrix
    center_indices = [[] for _ in range(num_centers)]
    
    # For each class, distribute samples to centers using Dirichlet distribution
    for class_idx in unique_labels:
        class_mask = (labels == class_idx)
        class_indices = np.where(class_mask)[0]
        n_class_samples = len(class_indices)
        
        if n_class_samples > 0:
            # Generate Dirichlet distribution for this class
            proportions = np.random.dirichlet(np.repeat(alpha, num_centers))
            proportions = proportions / proportions.sum()
            
            # Calculate number of samples for each center
            center_samples = (proportions * n_class_samples).astype(int)
            
            # Ensure minimum samples per class per center
            for i in range(num_centers):
                if center_samples[i] < min_samples_per_class:
                    center_samples[i] = min(min_samples_per_class, n_class_samples // num_centers)
            
            # Adjust for rounding errors and minimum constraints
            total_assigned = center_samples.sum()
            diff = n_class_samples - total_assigned
            if diff > 0:
                # Distribute remaining samples
                available_centers = [i for i in range(num_centers) if center_samples[i] < n_class_samples]
                if available_centers:
                    additions = np.random.choice(available_centers, diff, replace=True)
                    for i in additions:
                        center_samples[i] += 1
            elif diff < 0:
                # Remove excess samples
                excess_centers = np.argsort(center_samples)[::-1]  # Sort by size descending
                for i in excess_centers:
                    if diff >= 0:
                        break
                    can_remove = center_samples[i] - min_samples_per_class
                    if can_remove > 0:
                        remove = min(can_remove, -diff)
                        center_samples[i] -= remove
                        diff += remove
            
            # Shuffle and assign indices
            np.random.shuffle(class_indices)
            ptr = 0
            for center_id in range(num_centers):
                if center_samples[center_id] > 0:
                    center_indices[center_id].extend(
                        class_indices[ptr:ptr + center_samples[center_id]]
                    )
                    ptr += center_samples[center_id]
    
    # Shuffle indices within each center
    for center_id in range(num_centers):
        np.random.shuffle(center_indices[center_id])
    
    return center_indices

def select_reference_center(all_center_data, method='largest'):
    """
    Select which center to use for calculating preprocessing parameters
    """
    if method == 'largest':
        center_sizes = [len(X) for X, y in all_center_data]
        reference_center_id = np.argmax(center_sizes)
        print(f"Selected largest center (ID: {reference_center_id}) with {center_sizes[reference_center_id]} samples")
        
    elif method == 'random':
        reference_center_id = np.random.randint(0, len(all_center_data))
        print(f"Selected random center (ID: {reference_center_id})")
    else:
        raise ValueError("Method must be 'largest' or 'random'")
    
    return reference_center_id

def aggregate_preprocessing_params(preprocessing_params_list, center_sizes, method='weighted_aggregate'):
    """
    Aggregate preprocessing parameters from multiple centers using weighted aggregation.
    
    Args:
        preprocessing_params_list: List of preprocessing parameter dictionaries from each center
        center_sizes: List of center sizes (number of samples)
        
    Returns:
        dict: Aggregated preprocessing parameters
    """
    if not preprocessing_params_list:
        raise ValueError("preprocessing_params_list cannot be empty")
    
    if "equal" in method:
        # Equal weights
        center_sizes = [1 for _ in center_sizes]
        print("Using equal weights for aggregation of preprocessing parameters.")
    
    total_size = sum(center_sizes)
    weights = [size / total_size for size in center_sizes]
    
    aggregated = {
        'imputation': {},
        'normalization': {'mean': {}, 'std': {}},
        'label_encoders': {},
        'feature_selector': None,
        'selected_features': [],
        'n_features': preprocessing_params_list[0]['n_features']  # Assume same for all
    }
    
    # Collect all columns
    all_columns = set()
    for params in preprocessing_params_list:
        all_columns.update(params['imputation'].keys())
        all_columns.update(params['normalization']['mean'].keys())
        all_columns.update(params['label_encoders'].keys())
    
    categorical_columns = {col for params in preprocessing_params_list for col in params['label_encoders']}

    # Aggregate imputation
    for col in all_columns:
        numeric_values = []
        categorical_values = []
        weights_num = []
        weights_cat = []
        for params, weight in zip(preprocessing_params_list, weights):
            if col in params['imputation']:
                value = params['imputation'][col]
                if isinstance(value, (int, float)) and col not in categorical_columns:
                    numeric_values.append(value)
                    weights_num.append(weight)
                else:
                    categorical_values.append(value)
                    weights_cat.append(weight)
        
        if numeric_values:
            # Weighted mean for numeric
            aggregated['imputation'][col] = sum(v * w for v, w in zip(numeric_values, weights_num)) / sum(weights_num)
        elif categorical_values:
            # Most frequent for categorical (weighted vote of the centers)
            from collections import Counter
            counter = Counter()
            for value, weight in zip(categorical_values, weights_cat):
                counter[value] += weight
            aggregated['imputation'][col] = counter.most_common(1)[0][0]
    
    # Aggregate normalization
    for col in all_columns:
        means = []
        stds = []
        weights_norm = []
        for params, weight in zip(preprocessing_params_list, weights):
            if col in params['normalization']['mean']:
                means.append(params['normalization']['mean'][col])
                stds.append(params['normalization']['std'][col])
                weights_norm.append(weight)
        
        if means:
            global_mean = sum(m * w for m, w in zip(means, weights_norm)) / sum(weights_norm)
            aggregated['normalization']['mean'][col] = global_mean
            
            # Calculate global std: sqrt( sum(w_i * var_i) + sum(w_i * (mean_i - global_mean)^2) )
            variances = [s ** 2 for s in stds]
            weighted_var_sum = sum(v * w for v, w in zip(variances, weights_norm))
            mean_diff_sq = [(m - global_mean) ** 2 for m in means]
            weighted_mean_var = sum(md * w for md, w in zip(mean_diff_sq, weights_norm))
            global_var = weighted_var_sum + weighted_mean_var
            global_std = np.sqrt(global_var) if global_var > 0 else 1.0
            aggregated['normalization']['std'][col] = global_std
    
    # For label_encoders, take from the largest center (simplest approach)
    max_size_idx = center_sizes.index(max(center_sizes))
    aggregated['label_encoders'] = preprocessing_params_list[max_size_idx]['label_encoders'].copy()
    # Features absent at that center: use the next largest center where they are available
    for idx in sorted(range(len(center_sizes)), key=lambda i: -center_sizes[i]):
        for col, encoder in preprocessing_params_list[idx]['label_encoders'].items():
            aggregated['label_encoders'].setdefault(col, encoder)
    
    # Aggregate selected_features by frequency
    if preprocessing_params_list[0]['selected_features']:
        from collections import Counter
        feature_counts = Counter()
        for params, weight in zip(preprocessing_params_list, weights):
            for feature in params['selected_features']:
                feature_counts[feature] += weight
        
        # Select top n_features most frequent
        n_features = aggregated['n_features']
        if n_features:
            selected = [feat for feat, _ in feature_counts.most_common(n_features)]
            aggregated['selected_features'] = selected
    
    return aggregated

def find_high_missingness_features(center_train_features, max_missing_fraction):
    """
    Names of the features to exclude because of excessive missingness.

    Each center contributes only its number of missing values per feature and its number
    of rows. The counts are summed over the centers, so the result is the same for every
    client and does not depend on how the remaining preprocessing parameters are aggregated.

    Args:
        center_train_features: List of DataFrames with the training partition of each center
        max_missing_fraction: Features with a strictly higher fraction of missing values
            across the combined training partitions are excluded
    """
    if isinstance(max_missing_fraction, bool) or not 0 <= max_missing_fraction <= 1:
        raise ValueError(f"max_missing_fraction must be between 0 and 1, got {max_missing_fraction}")

    missing_counts = sum(X_train.isna().sum() for X_train in center_train_features)
    n_rows = sum(len(X_train) for X_train in center_train_features)

    missing_fraction = missing_counts / n_rows
    excluded = missing_fraction[missing_fraction > max_missing_fraction]
    if len(excluded) == len(missing_fraction):
        raise ValueError(f"All features have more than {max_missing_fraction:.0%} missing values")
    for name, fraction in excluded.items():
        print(f"Excluded feature '{name}': {fraction:.1%} missing values (limit {max_missing_fraction:.0%})")

    return excluded.index.tolist()

# Metadata of the last prepared local test set (patient_id, sex, y_true)
test_meta = {}

def prepare_dataset(X, y, center_id, config, center_indices=None):
    """
    Load and preprocess raw dataset for federated learning with feature selection
    
    This function will extract the following config values:
        center_id: Identifier for the federated node
        num_centers: Total number of federated centers
        alpha: Dirichlet concentration parameter for data partitioning
        reference_method: How to select reference center ('largest' or 'random')
        aggregation_method: How to aggregate preprocessing params ('reference' or 'weighted_aggregate')
        global_preprocessing_params: Precomputed parameters (if None, will calculate)
        n_features: Number of features to select (None for all features)
        feature_selection_method: Method for feature selection
        max_missing_fraction: Exclude features with a higher fraction of missing values
            across the combined training partitions (None disables the check)
        
    Returns:
        tuple: X_train, y_train, X_test, y_test
    """

    # Centralized baseline: the data is still partitioned into the original federation's
    # centers (so train/test splits match the federated runs), but the per-center train
    # and test splits are pooled into a single dataset served to a single client.
    centralized = config.get("centralized", False)
    if centralized:
        num_centers = config["centralized_num_partitions"]
    else:
        num_centers = config.get("num_clients", 5)
    alpha = config.get("dirichlet_alpha", 1.0)
    reference_method = config.get("reference_center_method", "largest")
    preprocessing_method = config.get("data_preprocessing_method", "reference")
    min_samples_per_class = config.get("min_samples_per_class", 10)
    partition_by_attribute = config.get("parititon_by_attribute", None)
    global_preprocessing_params = None
    n_features = config.get("n_features", None)
    feature_selection_method = config.get("feature_selection_method", "mutual_info")
    normalization_method = config.get("data_normalization", "global")
    max_missing_fraction = config.get("max_missing_fraction", None)
    seed_distrib = config.get("seed_distrib", 42)

    # np.random.seed(42)
    #  # For reproducibility of partitioning and reference selection
    seed = seed_distrib
    # if num_centers == 20:
    #     seed = 46
    np.random.seed(seed)  # For reproducibility of partitioning and reference selection
    # np.random.seed(config['seed'])  # For reproducibility of partitioning and reference selection

    if not center_indices:
        # Partition data using Dirichlet distribution
        if partition_by_attribute is not None:
            if isinstance(partition_by_attribute, int):
                if partition_by_attribute < 0 or partition_by_attribute >= X.shape[1]:
                    raise ValueError(
                        f"Invalid parititon_by_attribute index: {partition_by_attribute}"
                    )
                partition_labels = X.iloc[:, partition_by_attribute]
            else:
                if partition_by_attribute not in X.columns:
                    raise ValueError(
                        f"parititon_by_attribute column not found: {partition_by_attribute}"
                    )
                partition_labels = X[partition_by_attribute]
        else:
            partition_labels = y

        all_center_indices = partition_data_dirichlet(
            np.asarray(partition_labels), num_centers, alpha, min_samples_per_class
        )
    else:
        all_center_indices = center_indices

    # Preprocessing parameters are calculated from the training partition of each center only
    all_center_data = []
    for i, indices in enumerate(all_center_indices[:num_centers]):
        if len(indices) > 0:
            X_center, _, y_center, _, _ = _split_center(X, y, all_center_indices, i, config)
            all_center_data.append((X_center, y_center))
    if not all_center_data:
        raise ValueError("None of the centers has any data")

    # Convert target to binary classification if needed (used for feature selection)
    if y.nunique() > 2:
        y_median = pd.concat([y_center for _, y_center in all_center_data]).median()
        all_center_data = [(X_center, (y_center > y_median).astype(int)) for X_center, y_center in all_center_data]

    # Keep the raw features: the saved test set metadata must not depend on the exclusion
    X_raw = X
    if max_missing_fraction is not None:
        excluded_features = find_high_missingness_features(
            [X_center for X_center, _ in all_center_data], max_missing_fraction
        )
        if excluded_features and isinstance(partition_by_attribute, int):
            raise ValueError(
                "Set parititon_by_attribute to a column name: its index is no longer valid "
                f"after excluding features with missing values ({excluded_features})"
            )
        if partition_by_attribute in excluded_features:
            print(f"Warning: '{partition_by_attribute}' was excluded, so its fairness metrics are not computed")
        X = X.drop(columns=excluded_features)
        all_center_data = [(X_center.drop(columns=excluded_features), y_center) for X_center, y_center in all_center_data]

    # Calculate or use global preprocessing parameters
    if global_preprocessing_params is None:
        if preprocessing_method != 'reference' and "aggregate" not in preprocessing_method:
            raise ValueError("aggregation_method must be 'reference', 'equal_aggregate' or 'weighted_aggregate'")

        def center_params(X_center, y_center):
            return calculate_preprocessing_params(
                X_center, y_center, n_features=n_features, feature_selection_method=feature_selection_method
            )

        center_sizes = [len(X_center) for X_center, _ in all_center_data]
        if preprocessing_method == 'reference':
            # Select reference center and calculate parameters
            reference_center_id = select_reference_center(all_center_data, reference_method)
            X_reference, y_reference = all_center_data[reference_center_id]
            global_preprocessing_params = center_params(X_reference, y_reference)

            # Features absent at the reference center: use the centers where they are available
            absent = X_reference.columns[X_reference.isna().all()]
            if len(absent) > 0:
                fallback = aggregate_preprocessing_params(
                    [calculate_preprocessing_params(X_center[absent], y_center) for X_center, y_center in all_center_data],
                    center_sizes,
                )
                for key in ('imputation', 'label_encoders'):
                    global_preprocessing_params[key].update(fallback[key])
                for key in ('mean', 'std'):
                    global_preprocessing_params['normalization'][key].update(fallback['normalization'][key])
        else:
            # Calculate parameters for each center and aggregate
            global_preprocessing_params = aggregate_preprocessing_params(
                [center_params(X_center, y_center) for X_center, y_center in all_center_data],
                center_sizes, method=preprocessing_method,
            )
        
        print("Calculated global preprocessing parameters using", preprocessing_method)
    
    if centralized:
        X_trains, X_tests, y_trains, y_tests, test_positions = [], [], [], [], []
        for indices in all_center_indices[:num_centers]:
            if len(indices) < 2:
                continue
            indices = np.asarray(indices)
            X_c = X.iloc[indices].reset_index(drop=True)
            y_c = y.iloc[indices].reset_index(drop=True)
            Xtr, Xte, ytr, yte = train_test_split(
                X_c, y_c, test_size=0.3, random_state=config['seed'], stratify=y_c
            )
            X_trains.append(Xtr); X_tests.append(Xte)
            y_trains.append(ytr); y_tests.append(yte)
            test_positions.append(indices[Xte.index])
        X_train, X_test = pd.concat(X_trains), pd.concat(X_tests)
        y_train, y_test = pd.concat(y_trains), pd.concat(y_tests)
        positions = np.concatenate(test_positions)
    else:
        X_train, X_test, y_train, y_test, positions = _split_center(
            X, y, all_center_indices, center_id, config
        )

    # Keep global row ids, sex and labels of the local test set (used to save predictions)
    sex_column = config.get("sex_column", "Sex")
    test_meta.update(
        patient_id=X.index[positions].to_numpy(),
        sex=X_raw[sex_column].iloc[positions].to_numpy() if sex_column in X_raw.columns else np.full(len(positions), np.nan),
        y_true=np.asarray(y_test),
    )

    # Apply GLOBAL preprocessing parameters to both train and test sets
    X_train_processed, feature_names = apply_preprocessing(X_train, global_preprocessing_params, normalization=normalization_method)
    X_test_processed, _ = apply_preprocessing(X_test, global_preprocessing_params, normalization=normalization_method)

    return X_train_processed, y_train, X_test_processed, y_test

def _split_center(X, y, all_center_indices, center_id, config):
    """Train/test split of one center (or of the full dataset if center_id is None)."""
    if center_id is not None:
        # Get indices for the requested center
        if center_id >= len(all_center_indices) or len(all_center_indices[center_id]) == 0:
            raise ValueError(f"Center ID {center_id} has no data assigned")
        
        center_indices = all_center_indices[center_id]
        X_center = X.iloc[center_indices].reset_index(drop=True)
        y_center = y.iloc[center_indices].reset_index(drop=True)
    else:
        # Use full dataset if no center_id specified
        X_center = X
        y_center = y

    # Split into train/test for this center
    if len(X_center) > 1:
        X_train, X_test, y_train, y_test = train_test_split(
            X_center, y_center, test_size=0.3, random_state=config['seed'], stratify=y_center
        )
    else:
        X_train, y_train = X_center, y_center
        X_test, y_test = X_center.iloc[:0], y_center.iloc[:0]
    
    positions = np.asarray(center_indices)[X_test.index] if center_id is not None else X.index.get_indexer(X_test.index)
    return X_train, X_test, y_train, y_test, positions

def load_csv(data_path, center_id, config) -> Dataset:
    """
    Load a custom CSV dataset and apply federated preprocessing.

    If the CSV has a center column, each client loads the rows of its own center.
    Otherwise the rows are distributed across num_clients simulated centers.

    Required config keys:
        target_name: Name of the target column

    Optional config keys:
        feature_names: List of feature column names (None for all)
        center_id_name: Name of the center column (default: center_id)
        csv_path: Full path to a CSV file (overrides data_path)
        csv_filename: CSV filename when csv_path or data_path is a directory
    """
    csv_path = config.get("csv_path") or data_path
    if os.path.isdir(csv_path):
        csv_filename = config.get("csv_filename") or config.get("csv_file")
        if not csv_filename:
            raise ValueError("csv_filename (or csv_file) must be set when csv_path/data_path is a directory")
        csv_path = os.path.join(csv_path, csv_filename)

    target_name = config.get("target_name")
    if not target_name:
        raise ValueError("target_name must be set in config for the CSV dataset")

    available_columns = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if target_name not in available_columns:
        raise ValueError(f"Target column '{target_name}' not found in CSV")

    center_id_name = config.get("center_id_name") or "center_id"
    has_centers = center_id_name in available_columns
    if not has_centers and center_id_name != "center_id":
        # A custom name was requested explicitly, so do not silently simulate the centers
        raise ValueError(f"Center column '{center_id_name}' not found in CSV")

    feature_names = config.get("feature_names")
    if isinstance(feature_names, str):
        feature_names = [name.strip() for name in feature_names.split(",") if name.strip()]
    if not feature_names:
        feature_names = [name for name in available_columns if name not in (target_name, center_id_name)]
    missing_features = [name for name in feature_names if name not in available_columns]
    if missing_features:
        raise ValueError(f"Feature columns not found in CSV: {missing_features}")

    columns = {*feature_names, target_name}
    if has_centers:
        columns.add(center_id_name)
    data = pd.read_csv(csv_path, usecols=list(columns))

    center_indices = get_csv_center_indices(data[center_id_name], config) if has_centers else None

    X_train, y_train, X_test, y_test = prepare_dataset(
        data[feature_names], data[target_name], center_id, config, center_indices
    )

    return (X_train, y_train), (X_test, y_test)

def get_csv_center_indices(centers, config):
    """Row positions of each center; client i gets the i-th center in sorted order."""
    if centers.isna().any():
        raise ValueError(f"Center column '{centers.name}' has {centers.isna().sum()} rows without a value")

    rows_by_center = centers.groupby(centers).indices
    center_names = sorted(rows_by_center)

    num_centers = config["centralized_num_partitions"] if config.get("centralized") else config["num_clients"]
    if num_centers > len(center_names):
        raise ValueError(
            f"{num_centers} clients requested, but column '{centers.name}' has only {len(center_names)} centers"
        )
    if num_centers < len(center_names):
        print(f"Warning: only {num_centers} of {len(center_names)} centers are assigned to clients")
    for i, name in enumerate(center_names[:num_centers]):
        print(f"Client {i}: center '{name}' ({len(rows_by_center[name])} rows)")

    return [rows_by_center[name].tolist() for name in center_names]

def load_mnist(center_id=None, num_splits=5):
    """Loads the MNIST dataset using OpenML.
    OpenML dataset link: https://www.openml.org/d/554
    """
    mnist_openml = openml.datasets.get_dataset(554)
    Xy, _, _, _ = mnist_openml.get_data(dataset_format="array")
    X = Xy[:, :-1]  # the last column contains labels
    y = Xy[:, -1]
    # print(X.shape)
    # print(y.shape)
    # print(y[0])
    # First 60000 samples consist of the train set
    # x_train, y_train = X[:60000], y[:60000]
    # x_train, y_train = X[:1000], y[:1000]
    # # x_test, y_test = X[60000:], y[60000:]
    # x_test, y_test = X[1000:], y[1000:]
    x_train = X
    y_train = y

    if center_id != None:
        # Split the data
        kf = KFold(n_splits=num_splits, shuffle=True, random_state=42)
        for i, (train_index, test_index) in enumerate(kf.split(X)):
            if i + 1 != center_id:
                continue
            x_train, y_train = X[train_index], y[train_index]
            x_train, x_test, y_train, y_test = train_test_split(
                x_train, y_train, test_size=0.2, random_state=42
            )
            print(f"Loaded subset of MNIST with fold {i+1} out of {num_splits}.")
    else:
        x_train, y_train = X[:60000], y[:60000]
        x_test, y_test = X[60000:], y[60000:]

    # y_train = np.array(np.array(y_train, dtype=bool), dtype=float)
    # y_test = np.array(np.array(y_test, dtype=bool), dtype=float)
    x_train = x_train[:1000]
    y_train = y_train[:1000]
    x_test = x_test[:1000]
    y_test = y_test[:1000]

    return (x_train, y_train), (x_test, y_test)

def load_cvd(data_path, center_id, config) -> Dataset:
    id = center_id

    code_id = "f_eid"
    code_outcome = "Eval"

    data = pd.read_csv(os.path.join(data_path, "data_centerAll.csv"))
    X_data = data.drop([code_id, code_outcome], axis=1)
    y_data = data[code_outcome]

    X_train_processed, y_train, X_test_processed, y_test = prepare_dataset(X_data, y_data, center_id, config)

    return (X_train_processed, y_train), (X_test_processed, y_test)

def apply_ukbb_ablation_subsampling(data, label_key, config):
    """
    Apply one-factor-at-a-time dataset-level ablations for the UKB controlled study (E3).

    Operates on the full dataset before it is split into (real) centers, so centers keep
    their identity but may end up with fewer rows.

    Recognized config keys (all optional, default None = no-op = full UKB baseline):
        target_prevalence: float in (0, 1). Downsamples the negative class (without
            touching positives) so the overall positive prevalence matches this value.
            E.g. 0.14 to match the CDC Diabetes dataset's ~14% prevalence.
        sample_size_fraction: float in (0, 1]. Subsamples this fraction of all remaining
            patients (stratified by label), e.g. 0.10 to study sample-size effects.
    """
    seed = config.get("seed_distrib", config.get("seed", 42))
    rng = np.random.RandomState(seed)

    target_prevalence = config.get("target_prevalence")
    if target_prevalence is not None:
        pos_mask = data[label_key] == 1
        n_pos = int(pos_mask.sum())
        n_neg = int((~pos_mask).sum())
        n_neg_target = int(round(n_pos * (1 - target_prevalence) / target_prevalence))
        if n_neg_target < n_neg:
            neg_index = data.index[~pos_mask].to_numpy()
            keep_neg_index = rng.choice(neg_index, size=n_neg_target, replace=False)
            keep_index = np.sort(np.concatenate([data.index[pos_mask].to_numpy(), keep_neg_index]))
            data = data.loc[keep_index]
            print(f"Ablation: subsampled negatives for target_prevalence={target_prevalence} "
                  f"({n_neg} -> {n_neg_target} negatives, {n_pos} positives kept)")
        else:
            print(f"Ablation: target_prevalence={target_prevalence} is not higher than the current "
                  f"prevalence ({n_pos / (n_pos + n_neg):.4f}); skipping (would require upsampling)")

    sample_size_fraction = config.get("sample_size_fraction")
    if sample_size_fraction is not None:
        n_keep = int(round(len(data) * sample_size_fraction))
        _, data = train_test_split(
            data, test_size=n_keep, random_state=seed, stratify=data[label_key]
        )
        print(f"Ablation: subsampled patients to sample_size_fraction={sample_size_fraction} "
              f"({n_keep} rows kept)")

    return data.reset_index(drop=True)

def load_ukbb_cvd(data_path, center_id, config) -> Dataset:
    """
    Load UKBB CVD mortality dataset

    Args:
        data_path: Path to the dataset
        center_id: ID of the center to load
        config: Configuration dictionary

    """
    data_path = os.path.join(data_path, "CVDMortalityData.csv")
    data = pd.read_csv(data_path)

    center_key = 'f.54.0.0'
    patient_key = 'f.eid'
    label_key = 'label'

    data = apply_ukbb_ablation_subsampling(data, label_key, config)

    #Create a list of lists for each center_key with row indexes from that center
    center_keys = sorted(list(data[center_key].unique()))
    # convert to list of ints
    center_keys = set(int(center) for center in center_keys)
    center_indices = []
    for center in center_keys:
        center_indices.append(data.loc[(data[center_key] == center)].index.tolist())

    X = data.drop([label_key, center_key, patient_key], axis=1)
    y = data[label_key]

    X_train, y_train, X_test, y_test = prepare_dataset(X, y, center_id, config, center_indices)

    return (X_train, y_train), (X_test, y_test)

def load_kaggle_hf(data_path, center_id, config) -> Dataset:
    """
    Load Kaggle Heart Failure dataset for federated learning using prepare_dataset
    
    Args:
        data_path: Path to the dataset
        center_id: ID of the center (0: cleveland, 1: hungarian, 2: va, 3: switzerland, None: all)
        config: Configuration dictionary
        
    Returns:
        tuple: ((X_train, y_train), (X_test, y_test))
    """
    
    file_name = os.path.join(data_path, "kaggle_hf.csv")
    data = pd.read_csv(file_name)
    
    # Define centers
    centers = ['cleveland', 'hungarian', 'va', 'switzerland']
    
    # Map center_id to index
    center_id_mapped = None
    if center_id is not None:
        if center_id == 0:
            center_id_mapped = 0  # cleveland
        elif center_id == 1:
            center_id_mapped = 1  # hungarian
        elif center_id == 2:
            center_id_mapped = 2  # va
        elif center_id == 3:
            center_id_mapped = 3  # switzerland
        else:
            raise ValueError(f"Invalid center id: {center_id}")
    
    # Create center_indices
    center_indices = []
    for center in centers:
        indices = data.loc[data['data_center'] == center].index.tolist()
        center_indices.append(indices)
    
    # Prepare X and y
    X = data.drop(['HeartDisease', 'data_center'], axis=1)
    y = data['HeartDisease']
    
    X_train_processed, y_train, X_test_processed, y_test = prepare_dataset(X, y, center_id_mapped, config, center_indices)
    
    return (X_train_processed, y_train), (X_test_processed, y_test)

def load_libsvm(config, center_id=None, task_type="BINARY"):
    # ## Manually download and load the tabular dataset from LIBSVM data
    # Datasets can be downloaded from LIBSVM Data: https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/
    CLASSIFICATION_PATH = os.path.join("dataset", "binary_classification")
    REGRESSION_PATH = os.path.join("dataset", "regression")

    if not os.path.exists(CLASSIFICATION_PATH):
        os.makedirs(CLASSIFICATION_PATH)
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/cod-rna",
            f"{os.path.join(CLASSIFICATION_PATH, 'cod-rna')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/cod-rna.t",
            f"{os.path.join(CLASSIFICATION_PATH, 'cod-rna.t')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/cod-rna.r",
            f"{os.path.join(CLASSIFICATION_PATH, 'cod-rna.r')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/ijcnn1.t.bz2",
            f"{os.path.join(CLASSIFICATION_PATH, 'ijcnn1.t.bz2')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary/ijcnn1.tr.bz2",
            f"{os.path.join(CLASSIFICATION_PATH, 'ijcnn1.tr.bz2')}",
        )
        for filepath in os.listdir(CLASSIFICATION_PATH):
            if filepath[-3:] == "bz2":
                abs_filepath = os.path.join(CLASSIFICATION_PATH, filepath)
                with bz2.BZ2File(abs_filepath) as fr, open(
                    abs_filepath[:-4], "wb"
                ) as fw:
                    shutil.copyfileobj(fr, fw)

    if not os.path.exists(REGRESSION_PATH):
        os.makedirs(REGRESSION_PATH)
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/eunite2001",
            f"{os.path.join(REGRESSION_PATH, 'eunite2001')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/eunite2001.t",
            f"{os.path.join(REGRESSION_PATH, 'eunite2001.t')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/YearPredictionMSD.bz2",
            f"{os.path.join(REGRESSION_PATH, 'YearPredictionMSD.bz2')}",
        )
        urllib.request.urlretrieve(
            "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/regression/YearPredictionMSD.t.bz2",
            f"{os.path.join(REGRESSION_PATH, 'YearPredictionMSD.t.bz2')}",
        )
        for filepath in os.listdir(REGRESSION_PATH):
            if filepath[-3:] == "bz2":
                abs_filepath = os.path.join(REGRESSION_PATH, filepath)
                with bz2.BZ2File(abs_filepath) as fr, open(
                    abs_filepath[:-4], "wb"
                ) as fw:
                    shutil.copyfileobj(fr, fw)

    binary_train = ["cod-rna.t", "cod-rna", "ijcnn1.t"]
    binary_test = ["cod-rna.r", "cod-rna.t", "ijcnn1.tr"]
    reg_train = ["eunite2001", "YearPredictionMSD"]
    reg_test = ["eunite2001.t", "YearPredictionMSD.t"]

    # Select the downloaded training and test dataset
    if task_type == "BINARY":
        dataset_path = "dataset/binary_classification/"
        train = binary_train[0]
        test = binary_test[0]
    elif task_type == "REG":
        dataset_path = "dataset/regression/"
        train = reg_train[0]
        test = reg_test[0]

    data_train = load_svmlight_file(dataset_path + train, zero_based=False)
    data_test = load_svmlight_file(dataset_path + test, zero_based=False)

    print("Task type selected is: " + task_type)
    print("Training dataset is: " + train)
    print("Test dataset is: " + test)

    X_train = data_train[0].toarray()
    y_train = data_train[1]
    X_test = data_test[0].toarray()
    y_test = data_test[1]

    if task_type == "BINARY":
        y_train[y_train == -1] = 0
        y_test[y_test == -1] = 0

    num_clients = config["num_clients"]

    if center_id != None:
        trainset = TreeDataset(
            np.array(X_train, copy=True), np.array(y_train, copy=True)
        )
        testset = TreeDataset(np.array(X_test, copy=True), np.array(y_test, copy=True))
        trainloaders, valloaders, testloader = do_fl_partitioning(
            trainset,
            testset,
            batch_size="whole",
            pool_size=num_clients,
            val_ratio=0.0,
        )
        X_train, y_train = [], []
        print(f"ID: {center_id}")
        for sample in trainloaders[center_id - 1]:
            X_train.extend(sample[0].numpy())
            y_train.extend(sample[1].numpy())
            # y_train.extend(sample[1].numpy()/2.0 + 0.5)

        # X_test, y_test = [], []
        # for sample in valloaders[center_id-1]:
        #     X_test.extend(sample[0].numpy())
        #     y_test.extend(sample[1].numpy()/2.0 + 0.5)

        # print(len(X_train))
        # print(len(y_train))
        # print(X_train[0])
        # print(y_train)
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        # print(X_train.shape)
        # print(y_train.shape)

    train_unique = np.unique(y_train, return_counts=True)
    test_unique = np.unique(y_test, return_counts=True)
    # print(np.unique(y_train, return_counts=True))
    # print(np.unique(y_test, return_counts=True))
    train_max_acc = train_unique[1][0] / len(y_train)
    test_max_acc = test_unique[1][0] / len(y_test)
    # print(train_max_acc)
    # print(test_max_acc)
    return (X_train, y_train), (X_test, y_test)

def load_diabetes(center_id, config):
    """
    Load and preprocess diabetes dataset for federated learning with feature selection
    
    Args:
        center_id: Identifier for the federated node
        num_centers: Total number of federated centers
        alpha: Dirichlet concentration parameter for data partitioning
        reference_method: How to select reference center ('largest' or 'random')
        global_preprocessing_params: Precomputed parameters (if None, will calculate)
        n_features: Number of features to select (None for all features)
        feature_selection_method: Method for feature selection
        
    Returns:
        tuple: ((X_train, y_train), (X_test, y_test), preprocessing_params)
    """

    dataset_file = "dataset/cdc_diabetes_health_indicators.pkl"
    if os.path.exists(dataset_file):
        # Load from pickle
        with open(dataset_file, 'rb') as f:
            cdc_diabetes_health_indicators = pickle.load(f)
    else:
        # Download the dataset
        cdc_diabetes_health_indicators = fetch_ucirepo(id=891).data
        # save as pickle for faster loading next time
        dataset = {"features": cdc_diabetes_health_indicators.features, "targets": cdc_diabetes_health_indicators.targets}
        with open(dataset_file, 'wb') as f:
            pickle.dump(dataset, f)

    # Get features and target
    X = cdc_diabetes_health_indicators['features']
    y = cdc_diabetes_health_indicators['targets']

    # convert y to a pandas Series for easier handling
    y = pd.Series(y.values.flatten())

    # # # # Use fraction of data for faster testing (optional)
    # Centralized runs use num_clients == 1 but must reproduce the federated row order
    # (and hence the same Dirichlet partitioning), so they shuffle as well.
    if not config['num_clients'] == 1 or config.get('centralized', False):
        fraction = 1.0
        # Sample indices first, then select from both X and y
        sampled_indices = X.sample(frac=fraction, random_state=42).index
        X = X.loc[sampled_indices].reset_index(drop=True)
        y = y.loc[sampled_indices].reset_index(drop=True)
    
    X_train_processed, y_train, X_test_processed, y_test = prepare_dataset(X, y, center_id, config)

    return (X_train_processed, y_train), (X_test_processed, y_test)


def _load_dataset(config, id=None):
    if config["dataset"] == "mnist":
        return load_mnist(id, config["num_clients"])
    elif config["dataset"] == "cvd":
        return load_cvd(config["data_path"], id, config)
    elif config["dataset"] == "ukbb_cvd":
        return load_ukbb_cvd(config["data_path"], id, config)
    elif config["dataset"] == "kaggle_hf":
        return load_kaggle_hf(config["data_path"], id, config)
    elif config["dataset"] == "diabetes":
        return load_diabetes(id, config)
    elif config["dataset"] == "libsvm":
        return load_libsvm(config, id)
    elif config["dataset"] == "csv":
        return load_csv(config["data_path"], id, config)
    else:
        raise ValueError("Invalid dataset name")

def load_dataset(config, id=None):
    """Returns (train, test, val): 70% train, 30% held out of which 1/3 is validation (10%) and 2/3 final test (20%)."""
    train, (X_held, y_held) = _load_dataset(config, id)
    take = lambda a, i: a.iloc[i] if hasattr(a, "iloc") else a[i]
    val_idx, test_idx = train_test_split(
        np.arange(len(y_held)), test_size=2 / 3, random_state=config['seed'], stratify=np.asarray(y_held)
    )
    if "patient_id" in test_meta:  # keep saved predictions aligned with the final test set only
        for key in ("patient_id", "sex", "y_true"):
            test_meta[key] = test_meta[key][test_idx]
    return train, (take(X_held, test_idx), take(y_held, test_idx)), (take(X_held, val_idx), take(y_held, val_idx))

def get_stratifiedPartitions(n_splits,test_size, random_state):
    sss = StratifiedShuffleSplit(n_splits=n_splits,test_size=test_size, random_state=random_state)
    return sss

def split_partitions(n_splits,test_size, random_state,X_data, y_data):
    sss = get_stratifiedPartitions(n_splits,test_size, random_state)
    splits_nested = (sss.split(X_data, y_data))
    return splits_nested
