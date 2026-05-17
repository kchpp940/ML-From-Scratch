"""
Deprecated evaluation metrics compatibility layer.

This module re-exports evaluation metrics from mlfromscratch.evaluation
with deprecation warnings. It exists solely for backward compatibility
and should not be imported by new code.

New code should import directly from mlfromscratch.evaluation.
"""
from __future__ import division
import warnings

from mlfromscratch.evaluation.constants import DEPRECATION_MESSAGE

from mlfromscratch.evaluation import (
    accuracy_score as _accuracy_score,
    precision_score as _precision_score,
    recall_score as _recall_score,
    f1_score as _f1_score,
    mean_squared_error as _mean_squared_error,
    mean_absolute_error as _mean_absolute_error,
    r2_score as _r2_score,
    silhouette_score as _silhouette_score,
    evaluate as _evaluate,
    print_evaluation_results as _print_evaluation_results,
)


def accuracy_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _accuracy_score(*args, **kwargs)


def precision_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _precision_score(*args, **kwargs)


def recall_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _recall_score(*args, **kwargs)


def f1_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _f1_score(*args, **kwargs)


def mean_squared_error(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _mean_squared_error(*args, **kwargs)


def mean_absolute_error(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _mean_absolute_error(*args, **kwargs)


def r2_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _r2_score(*args, **kwargs)


def silhouette_score(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _silhouette_score(*args, **kwargs)


def evaluate(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _evaluate(*args, **kwargs)


def print_evaluation_results(*args, **kwargs):
    warnings.warn(DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
    return _print_evaluation_results(*args, **kwargs)
