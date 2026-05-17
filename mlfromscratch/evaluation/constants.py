from __future__ import division

TASK_CLASSIFICATION = 'classification'
TASK_REGRESSION = 'regression'
TASK_CLUSTERING = 'clustering'

VALID_TASK_TYPES = (TASK_CLASSIFICATION, TASK_REGRESSION, TASK_CLUSTERING)

METRIC_ACCURACY = 'accuracy'
METRIC_PRECISION = 'precision'
METRIC_RECALL = 'recall'
METRIC_F1 = 'f1'
METRIC_MSE = 'mse'
METRIC_MAE = 'mae'
METRIC_R2 = 'r2'
METRIC_SILHOUETTE = 'silhouette'

CLASSIFICATION_METRICS = (
    METRIC_ACCURACY,
    METRIC_PRECISION,
    METRIC_RECALL,
    METRIC_F1,
)

REGRESSION_METRICS = (
    METRIC_MSE,
    METRIC_MAE,
    METRIC_R2,
)

CLUSTERING_METRICS = (
    METRIC_SILHOUETTE,
)

DEFAULT_METRICS = {
    TASK_CLASSIFICATION: list(CLASSIFICATION_METRICS),
    TASK_REGRESSION: list(REGRESSION_METRICS),
    TASK_CLUSTERING: list(CLUSTERING_METRICS),
}

METRIC_DISPLAY_NAMES = {
    METRIC_ACCURACY: 'Accuracy',
    METRIC_PRECISION: 'Precision',
    METRIC_RECALL: 'Recall',
    METRIC_F1: 'F1 Score',
    METRIC_MSE: 'Mean Squared Error',
    'mean_squared_error': 'Mean Squared Error',
    METRIC_MAE: 'Mean Absolute Error',
    'mean_absolute_error': 'Mean Absolute Error',
    METRIC_R2: 'R2 Score',
    METRIC_SILHOUETTE: 'Silhouette Score',
    'silhouette_score': 'Silhouette Score',
}

METRIC_DISPLAY_ORDER = {
    TASK_CLASSIFICATION: [
        METRIC_ACCURACY,
        METRIC_PRECISION,
        METRIC_RECALL,
        METRIC_F1,
    ],
    TASK_REGRESSION: [
        METRIC_MSE,
        METRIC_MAE,
        METRIC_R2,
    ],
    TASK_CLUSTERING: [
        METRIC_SILHOUETTE,
    ],
}

DEPRECATION_MESSAGE = (
    "Importing evaluation metrics from mlfromscratch.utils is deprecated. "
    "Please import from mlfromscratch.evaluation instead."
)
