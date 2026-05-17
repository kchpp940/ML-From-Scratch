from __future__ import division
import numpy as np
import math
from .constants import (
    VALID_TASK_TYPES,
    TASK_CLASSIFICATION,
    TASK_REGRESSION,
    TASK_CLUSTERING,
    DEFAULT_METRICS,
    METRIC_DISPLAY_NAMES,
    METRIC_DISPLAY_ORDER,
    METRIC_ACCURACY,
    METRIC_PRECISION,
    METRIC_RECALL,
    METRIC_F1,
    METRIC_MSE,
    METRIC_MAE,
    METRIC_R2,
    METRIC_SILHOUETTE,
)


def accuracy_score(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred, axis=0) / len(y_true)
    return accuracy


def precision_score(y_true, y_pred, average='macro'):
    unique_labels = np.unique(np.concatenate((y_true, y_pred)))
    precisions = []
    for label in unique_labels:
        tp = np.sum((y_pred == label) & (y_true == label))
        fp = np.sum((y_pred == label) & (y_true != label))
        if tp + fp == 0:
            precisions.append(0.0)
        else:
            precisions.append(tp / (tp + fp))
    if average == 'macro':
        return np.mean(precisions)
    elif average == 'micro':
        tp_total = np.sum([np.sum((y_pred == l) & (y_true == l)) for l in unique_labels])
        fp_total = np.sum([np.sum((y_pred == l) & (y_true != l)) for l in unique_labels])
        return tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    return precisions


def recall_score(y_true, y_pred, average='macro'):
    unique_labels = np.unique(np.concatenate((y_true, y_pred)))
    recalls = []
    for label in unique_labels:
        tp = np.sum((y_pred == label) & (y_true == label))
        fn = np.sum((y_pred != label) & (y_true == label))
        if tp + fn == 0:
            recalls.append(0.0)
        else:
            recalls.append(tp / (tp + fn))
    if average == 'macro':
        return np.mean(recalls)
    elif average == 'micro':
        tp_total = np.sum([np.sum((y_pred == l) & (y_true == l)) for l in unique_labels])
        fn_total = np.sum([np.sum((y_pred != l) & (y_true == l)) for l in unique_labels])
        return tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    return recalls


def f1_score(y_true, y_pred, average='macro'):
    unique_labels = np.unique(np.concatenate((y_true, y_pred)))
    f1s = []
    for label in unique_labels:
        tp = np.sum((y_pred == label) & (y_true == label))
        fp = np.sum((y_pred == label) & (y_true != label))
        fn = np.sum((y_pred != label) & (y_true == label))
        if tp + fp == 0 or tp + fn == 0:
            f1s.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            if precision + recall == 0:
                f1s.append(0.0)
            else:
                f1s.append(2 * precision * recall / (precision + recall))
    if average == 'macro':
        return np.mean(f1s)
    elif average == 'micro':
        tp_total = np.sum([np.sum((y_pred == l) & (y_true == l)) for l in unique_labels])
        fp_total = np.sum([np.sum((y_pred == l) & (y_true != l)) for l in unique_labels])
        fn_total = np.sum([np.sum((y_pred != l) & (y_true == l)) for l in unique_labels])
        if (tp_total + fp_total) == 0 or (tp_total + fn_total) == 0:
            return 0.0
        precision_micro = tp_total / (tp_total + fp_total)
        recall_micro = tp_total / (tp_total + fn_total)
        if precision_micro + recall_micro == 0:
            return 0.0
        return 2 * precision_micro * recall_micro / (precision_micro + recall_micro)
    return f1s


def mean_squared_error(y_true, y_pred):
    mse = np.mean(np.power(y_true - y_pred, 2))
    return mse


def mean_absolute_error(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    return mae


def r2_score(y_true, y_pred):
    ss_res = np.sum(np.power(y_true - y_pred, 2))
    ss_tot = np.sum(np.power(y_true - np.mean(y_true), 2))
    if ss_tot == 0:
        return 0.0
    return 1 - (ss_res / ss_tot)


def silhouette_score(X, labels):
    n_samples = len(X)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters <= 1 or n_clusters >= n_samples:
        return 0.0
    
    label_to_idx = {label: np.where(labels == label)[0] for label in unique_labels}
    
    silhouette_values = []
    
    for i in range(n_samples):
        own_label = labels[i]
        own_cluster = label_to_idx[own_label]
        
        if len(own_cluster) == 1:
            silhouette_values.append(0.0)
            continue
        
        a_i = np.mean([np.linalg.norm(X[i] - X[j]) for j in own_cluster if j != i])
        
        b_i = float('inf')
        for other_label in unique_labels:
            if other_label == own_label:
                continue
            other_cluster = label_to_idx[other_label]
            dist = np.mean([np.linalg.norm(X[i] - X[j]) for j in other_cluster])
            if dist < b_i:
                b_i = dist
        
        if b_i == float('inf'):
            silhouette_values.append(0.0)
        else:
            s_i = (b_i - a_i) / max(a_i, b_i)
            silhouette_values.append(s_i)
    
    return np.mean(silhouette_values)


def evaluate(y_true=None, y_pred=None, X=None, labels=None, task_type=TASK_CLASSIFICATION, metrics=None):
    if task_type not in VALID_TASK_TYPES:
        raise ValueError(
            f"Unknown task_type: {task_type}. Must be one of {VALID_TASK_TYPES}"
        )

    if task_type in (TASK_CLASSIFICATION, TASK_REGRESSION):
        if y_true is None or y_pred is None:
            raise ValueError(
                f"y_true and y_pred must be provided for task_type '{task_type}'"
            )
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"y_true shape {y_true.shape} does not match y_pred shape {y_pred.shape}"
            )
        if len(y_true) == 0:
            raise ValueError("y_true and y_pred cannot be empty")

    if task_type == TASK_CLUSTERING:
        if X is None or labels is None:
            raise ValueError(
                "X and labels must be provided for task_type 'clustering'"
            )
        X = np.asarray(X)
        labels = np.asarray(labels)
        if len(X) != len(labels):
            raise ValueError(
                f"X length {len(X)} does not match labels length {len(labels)}"
            )
        if len(X) == 0:
            raise ValueError("X and labels cannot be empty")

    if metrics is None:
        metrics = DEFAULT_METRICS[task_type]

    results = {}

    for metric in metrics:
        metric_lower = metric.lower()
        if task_type == TASK_CLASSIFICATION:
            if metric_lower == METRIC_ACCURACY:
                results[METRIC_ACCURACY] = accuracy_score(y_true, y_pred)
            elif metric_lower == METRIC_PRECISION:
                results[METRIC_PRECISION] = precision_score(y_true, y_pred)
            elif metric_lower == METRIC_RECALL:
                results[METRIC_RECALL] = recall_score(y_true, y_pred)
            elif metric_lower == METRIC_F1:
                results[METRIC_F1] = f1_score(y_true, y_pred)
            else:
                raise ValueError(f"Unknown classification metric: {metric}")
        elif task_type == TASK_REGRESSION:
            if metric_lower in (METRIC_MSE, 'mean_squared_error'):
                results[METRIC_MSE] = mean_squared_error(y_true, y_pred)
            elif metric_lower in (METRIC_MAE, 'mean_absolute_error'):
                results[METRIC_MAE] = mean_absolute_error(y_true, y_pred)
            elif metric_lower == METRIC_R2:
                results[METRIC_R2] = r2_score(y_true, y_pred)
            else:
                raise ValueError(f"Unknown regression metric: {metric}")
        elif task_type == TASK_CLUSTERING:
            if metric_lower in (METRIC_SILHOUETTE, 'silhouette_score'):
                results[METRIC_SILHOUETTE] = silhouette_score(X, labels)
            else:
                raise ValueError(f"Unknown clustering metric: {metric}")

    return results


def print_evaluation_results(results, task_type=None, title=None):
    if title:
        print(f"\n{'=' * 40}")
        print(f"  {title}")
        print(f"{'=' * 40}")

    if task_type is not None and task_type in METRIC_DISPLAY_ORDER:
        ordered_keys = [
            k for k in METRIC_DISPLAY_ORDER[task_type] if k in results
        ]
        remaining = [k for k in results if k not in METRIC_DISPLAY_ORDER[task_type]]
        display_order = ordered_keys + remaining
    else:
        display_order = list(results.keys())

    for key in display_order:
        value = results[key]
        display_name = METRIC_DISPLAY_NAMES.get(key.lower(), key)
        if isinstance(value, float):
            print(f"  {display_name:25s}: {value:.6f}")
        else:
            print(f"  {display_name:25s}: {value}")

    if title:
        print(f"{'=' * 40}\n")
