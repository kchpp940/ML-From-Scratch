from __future__ import division, print_function
import os
import re
import unittest
import warnings
import numpy as np
from mlfromscratch.evaluation import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    silhouette_score,
    evaluate,
    print_evaluation_results,
    TASK_CLASSIFICATION,
    TASK_REGRESSION,
    TASK_CLUSTERING,
    VALID_TASK_TYPES,
    METRIC_ACCURACY,
    METRIC_PRECISION,
    METRIC_RECALL,
    METRIC_F1,
    METRIC_MSE,
    METRIC_MAE,
    METRIC_R2,
    METRIC_SILHOUETTE,
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
    CLUSTERING_METRICS,
    DEFAULT_METRICS,
    METRIC_DISPLAY_NAMES,
    METRIC_DISPLAY_ORDER,
)


class TestClassificationMetrics(unittest.TestCase):

    def test_accuracy_score(self):
        y_true = np.array([0, 1, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(accuracy_score(y_true, y_pred), 5/6)

    def test_accuracy_score_perfect(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([0, 1, 2])
        self.assertEqual(accuracy_score(y_true, y_pred), 1.0)

    def test_accuracy_score_all_wrong(self):
        y_true = np.array([0, 1, 2])
        y_pred = np.array([1, 2, 0])
        self.assertEqual(accuracy_score(y_true, y_pred), 0.0)

    def test_precision_score_macro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(precision_score(y_true, y_pred, average='macro'), 0.8888889, places=4)

    def test_precision_score_micro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(precision_score(y_true, y_pred, average='micro'), 5/6, places=4)

    def test_precision_score_single_class(self):
        y_true = np.array([0, 0, 0])
        y_pred = np.array([0, 0, 1])
        self.assertAlmostEqual(precision_score(y_true, y_pred), 0.5, places=4)

    def test_recall_score_macro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 0, 1, 2, 1])
        self.assertAlmostEqual(recall_score(y_true, y_pred, average='macro'), 0.6666667, places=4)

    def test_recall_score_micro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 0, 1, 2, 1])
        self.assertAlmostEqual(recall_score(y_true, y_pred, average='micro'), 4/6, places=4)

    def test_f1_score_macro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(f1_score(y_true, y_pred, average='macro'), 0.8222222, places=4)

    def test_f1_score_micro(self):
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        self.assertAlmostEqual(f1_score(y_true, y_pred, average='micro'), 5/6, places=4)

    def test_precision_recall_f1_imbalanced(self):
        y_true = np.array([0, 0, 0, 0, 0, 1, 1])
        y_pred = np.array([0, 0, 0, 0, 1, 1, 1])
        macro_p = precision_score(y_true, y_pred, average='macro')
        micro_p = precision_score(y_true, y_pred, average='micro')
        self.assertNotAlmostEqual(macro_p, micro_p, places=4)


class TestRegressionMetrics(unittest.TestCase):

    def test_mean_squared_error(self):
        y_true = np.array([3.0, 2.7, 1.5, 4.0])
        y_pred = np.array([2.8, 2.9, 1.4, 3.9])
        self.assertAlmostEqual(mean_squared_error(y_true, y_pred), 0.025, places=4)

    def test_mean_squared_error_perfect(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])
        self.assertEqual(mean_squared_error(y_true, y_pred), 0.0)

    def test_mean_absolute_error(self):
        y_true = np.array([3.0, 2.7, 1.5, 4.0])
        y_pred = np.array([2.8, 2.9, 1.4, 3.9])
        self.assertAlmostEqual(mean_absolute_error(y_true, y_pred), 0.15, places=4)

    def test_r2_score_perfect(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(r2_score(y_true, y_pred), 1.0)

    def test_r2_score_meanguess(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([2.5, 2.5, 2.5, 2.5])
        self.assertEqual(r2_score(y_true, y_pred), 0.0)

    def test_r2_score_negative(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([4.0, 3.0, 2.0, 1.0])
        self.assertLess(r2_score(y_true, y_pred), 0)


class TestClusteringMetrics(unittest.TestCase):

    def test_silhouette_score_basic(self):
        X = np.array([[1, 2], [1, 3], [2, 2], [10, 10], [10, 11], [11, 10]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        score = silhouette_score(X, labels)
        self.assertGreater(score, 0.7)
        self.assertLessEqual(score, 1.0)

    def test_silhouette_score_single_cluster(self):
        X = np.array([[1, 2], [1, 3], [2, 2]])
        labels = np.array([0, 0, 0])
        self.assertEqual(silhouette_score(X, labels), 0.0)

    def test_silhouette_score_all_singletons(self):
        X = np.array([[1, 2], [3, 4], [5, 6]])
        labels = np.array([0, 1, 2])
        self.assertEqual(silhouette_score(X, labels), 0.0)

    def test_silhouette_score_single_point_cluster(self):
        X = np.array([[1, 2], [1, 3], [10, 10], [10, 11], [5, 5]])
        labels = np.array([0, 0, 1, 1, 2])
        score = silhouette_score(X, labels)
        self.assertIsInstance(score, float)


class TestEvaluateFunction(unittest.TestCase):

    def test_evaluate_classification_default(self):
        y_true = np.array([0, 1, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        results = evaluate(y_true, y_pred, task_type='classification')
        self.assertIn('accuracy', results)
        self.assertIn('precision', results)
        self.assertIn('recall', results)
        self.assertIn('f1', results)

    def test_evaluate_classification_custom_metrics(self):
        y_true = np.array([0, 1, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        results = evaluate(y_true, y_pred, task_type='classification', metrics=['accuracy'])
        self.assertEqual(len(results), 1)
        self.assertIn('accuracy', results)

    def test_evaluate_regression_default(self):
        y_true = np.array([3.0, 2.7, 1.5, 4.0])
        y_pred = np.array([2.8, 2.9, 1.4, 3.9])
        results = evaluate(y_true, y_pred, task_type='regression')
        self.assertIn('mse', results)
        self.assertIn('mae', results)
        self.assertIn('r2', results)

    def test_evaluate_clustering_default(self):
        X = np.array([[1, 2], [1, 3], [2, 2], [10, 10], [10, 11], [11, 10]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        results = evaluate(X=X, labels=labels, task_type='clustering')
        self.assertIn('silhouette', results)

    def test_evaluate_invalid_task_type(self):
        with self.assertRaises(ValueError) as context:
            evaluate(y_true=[0, 1], y_pred=[0, 1], task_type='invalid')
        self.assertIn("Unknown task_type", str(context.exception))
        self.assertIn(str(VALID_TASK_TYPES), str(context.exception))

    def test_evaluate_classification_missing_arguments(self):
        with self.assertRaises(ValueError) as context:
            evaluate(task_type='classification')
        self.assertIn("y_true and y_pred must be provided", str(context.exception))

    def test_evaluate_regression_shape_mismatch(self):
        with self.assertRaises(ValueError) as context:
            evaluate(y_true=[0, 1, 2], y_pred=[0, 1], task_type='regression')
        self.assertIn("does not match", str(context.exception))

    def test_evaluate_clustering_missing_arguments(self):
        with self.assertRaises(ValueError) as context:
            evaluate(task_type='clustering')
        self.assertIn("X and labels must be provided", str(context.exception))

    def test_evaluate_clustering_length_mismatch(self):
        X = [[1, 2], [3, 4], [5, 6]]
        labels = [0, 1]
        with self.assertRaises(ValueError) as context:
            evaluate(X=X, labels=labels, task_type='clustering')
        self.assertIn("does not match", str(context.exception))

    def test_evaluate_empty_input(self):
        with self.assertRaises(ValueError) as context:
            evaluate(y_true=[], y_pred=[], task_type='classification')
        self.assertIn("cannot be empty", str(context.exception))

    def test_evaluate_classification_unknown_metric(self):
        with self.assertRaises(ValueError) as context:
            evaluate(y_true=[0, 1], y_pred=[0, 1], task_type='classification', metrics=['invalid_metric'])
        self.assertIn("Unknown classification metric", str(context.exception))

    def test_evaluate_regression_unknown_metric(self):
        with self.assertRaises(ValueError) as context:
            evaluate(y_true=[1.0, 2.0], y_pred=[1.0, 2.0], task_type='regression', metrics=['invalid_metric'])
        self.assertIn("Unknown regression metric", str(context.exception))

    def test_evaluate_clustering_unknown_metric(self):
        X = [[1, 2], [3, 4]]
        labels = [0, 1]
        with self.assertRaises(ValueError) as context:
            evaluate(X=X, labels=labels, task_type='clustering', metrics=['invalid_metric'])
        self.assertIn("Unknown clustering metric", str(context.exception))

    def test_evaluate_accepts_list_input(self):
        y_true = [0, 1, 0, 1]
        y_pred = [0, 1, 1, 1]
        results = evaluate(y_true, y_pred, task_type='classification')
        self.assertIn('accuracy', results)


class TestPrintEvaluationResults(unittest.TestCase):

    def test_print_with_title(self):
        results = {'accuracy': 0.95, 'precision': 0.94, 'recall': 0.93, 'f1': 0.935}
        try:
            print_evaluation_results(results, title="Test Results")
        except Exception as e:
            self.fail(f"print_evaluation_results raised {e}")

    def test_print_without_title(self):
        results = {'mse': 0.025, 'mae': 0.15, 'r2': 0.95}
        try:
            print_evaluation_results(results)
        except Exception as e:
            self.fail(f"print_evaluation_results raised {e}")

    def test_print_empty_results(self):
        try:
            print_evaluation_results({})
        except Exception as e:
            self.fail(f"print_evaluation_results raised {e}")


class TestEvaluationConstants(unittest.TestCase):
    """
    Verify that evaluation constants are fixed and match public API contracts.
    These tests prevent silent drift in the evaluation interface.
    """

    def test_task_type_constants(self):
        self.assertEqual(TASK_CLASSIFICATION, 'classification')
        self.assertEqual(TASK_REGRESSION, 'regression')
        self.assertEqual(TASK_CLUSTERING, 'clustering')
        self.assertEqual(
            VALID_TASK_TYPES,
            ('classification', 'regression', 'clustering'),
        )

    def test_metric_key_constants(self):
        self.assertEqual(METRIC_ACCURACY, 'accuracy')
        self.assertEqual(METRIC_PRECISION, 'precision')
        self.assertEqual(METRIC_RECALL, 'recall')
        self.assertEqual(METRIC_F1, 'f1')
        self.assertEqual(METRIC_MSE, 'mse')
        self.assertEqual(METRIC_MAE, 'mae')
        self.assertEqual(METRIC_R2, 'r2')
        self.assertEqual(METRIC_SILHOUETTE, 'silhouette')

    def test_classification_metrics_order(self):
        self.assertEqual(
            CLASSIFICATION_METRICS,
            ('accuracy', 'precision', 'recall', 'f1'),
        )

    def test_regression_metrics_order(self):
        self.assertEqual(
            REGRESSION_METRICS,
            ('mse', 'mae', 'r2'),
        )

    def test_clustering_metrics_order(self):
        self.assertEqual(
            CLUSTERING_METRICS,
            ('silhouette',),
        )

    def test_default_metrics_match(self):
        self.assertEqual(
            DEFAULT_METRICS[TASK_CLASSIFICATION],
            list(CLASSIFICATION_METRICS),
        )
        self.assertEqual(
            DEFAULT_METRICS[TASK_REGRESSION],
            list(REGRESSION_METRICS),
        )
        self.assertEqual(
            DEFAULT_METRICS[TASK_CLUSTERING],
            list(CLUSTERING_METRICS),
        )

    def test_display_names_are_fixed(self):
        self.assertEqual(METRIC_DISPLAY_NAMES['accuracy'], 'Accuracy')
        self.assertEqual(METRIC_DISPLAY_NAMES['precision'], 'Precision')
        self.assertEqual(METRIC_DISPLAY_NAMES['recall'], 'Recall')
        self.assertEqual(METRIC_DISPLAY_NAMES['f1'], 'F1 Score')
        self.assertEqual(METRIC_DISPLAY_NAMES['mse'], 'Mean Squared Error')
        self.assertEqual(METRIC_DISPLAY_NAMES['mae'], 'Mean Absolute Error')
        self.assertEqual(METRIC_DISPLAY_NAMES['r2'], 'R2 Score')
        self.assertEqual(METRIC_DISPLAY_NAMES['silhouette'], 'Silhouette Score')

    def test_display_order_matches_default_metrics(self):
        self.assertEqual(
            METRIC_DISPLAY_ORDER[TASK_CLASSIFICATION],
            list(CLASSIFICATION_METRICS),
        )
        self.assertEqual(
            METRIC_DISPLAY_ORDER[TASK_REGRESSION],
            list(REGRESSION_METRICS),
        )
        self.assertEqual(
            METRIC_DISPLAY_ORDER[TASK_CLUSTERING],
            list(CLUSTERING_METRICS),
        )


class TestEvaluateReturnKeys(unittest.TestCase):
    """
    Verify that evaluate() returns the exact keys defined in constants,
    with no extra or missing keys, and in the expected order.
    """

    def test_classification_returns_defined_keys(self):
        y_true = np.array([0, 1, 0, 1, 2, 2])
        y_pred = np.array([0, 1, 1, 1, 2, 2])
        results = evaluate(y_true, y_pred, task_type=TASK_CLASSIFICATION)
        self.assertEqual(
            set(results.keys()),
            set(CLASSIFICATION_METRICS),
            "Classification evaluate() must return exactly the keys in CLASSIFICATION_METRICS",
        )
        self.assertEqual(
            list(results.keys()),
            list(CLASSIFICATION_METRICS),
            "Classification evaluate() must return keys in CLASSIFICATION_METRICS order",
        )

    def test_regression_returns_defined_keys(self):
        y_true = np.array([3.0, 2.7, 1.5, 4.0])
        y_pred = np.array([2.8, 2.9, 1.4, 3.9])
        results = evaluate(y_true, y_pred, task_type=TASK_REGRESSION)
        self.assertEqual(
            set(results.keys()),
            set(REGRESSION_METRICS),
            "Regression evaluate() must return exactly the keys in REGRESSION_METRICS",
        )
        self.assertEqual(
            list(results.keys()),
            list(REGRESSION_METRICS),
            "Regression evaluate() must return keys in REGRESSION_METRICS order",
        )

    def test_clustering_returns_defined_keys(self):
        X = np.array([[1, 2], [1, 3], [2, 2], [10, 10], [10, 11], [11, 10]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        results = evaluate(X=X, labels=labels, task_type=TASK_CLUSTERING)
        self.assertEqual(
            set(results.keys()),
            set(CLUSTERING_METRICS),
            "Clustering evaluate() must return exactly the keys in CLUSTERING_METRICS",
        )
        self.assertEqual(
            list(results.keys()),
            list(CLUSTERING_METRICS),
            "Clustering evaluate() must return keys in CLUSTERING_METRICS order",
        )

    def test_evaluate_uses_constant_keys_for_custom_metrics(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 1, 1])
        results = evaluate(
            y_true, y_pred,
            task_type=TASK_CLASSIFICATION,
            metrics=['precision', 'recall'],
        )
        self.assertEqual(
            set(results.keys()),
            {METRIC_PRECISION, METRIC_RECALL},
            "Even with custom metrics, evaluate() must return constant key names",
        )

    def test_invalid_classification_metric_raises_clear_error(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        with self.assertRaises(ValueError) as context:
            evaluate(
                y_true, y_pred,
                task_type=TASK_CLASSIFICATION,
                metrics=['accuracy', 'invalid_metric'],
            )
        self.assertIn("Unknown classification metric", str(context.exception))
        self.assertIn("invalid_metric", str(context.exception))

    def test_invalid_regression_metric_raises_clear_error(self):
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([1.0, 2.0])
        with self.assertRaises(ValueError) as context:
            evaluate(
                y_true, y_pred,
                task_type=TASK_REGRESSION,
                metrics=['mse', 'invalid_metric'],
            )
        self.assertIn("Unknown regression metric", str(context.exception))
        self.assertIn("invalid_metric", str(context.exception))

    def test_invalid_clustering_metric_raises_clear_error(self):
        X = np.array([[1, 2], [3, 4]])
        labels = np.array([0, 1])
        with self.assertRaises(ValueError) as context:
            evaluate(
                X=X, labels=labels,
                task_type=TASK_CLUSTERING,
                metrics=['silhouette', 'invalid_metric'],
            )
        self.assertIn("Unknown clustering metric", str(context.exception))
        self.assertIn("invalid_metric", str(context.exception))

    def test_multiple_invalid_metrics_reports_first_error(self):
        y_true = np.array([0, 1])
        y_pred = np.array([0, 1])
        with self.assertRaises(ValueError) as context:
            evaluate(
                y_true, y_pred,
                task_type=TASK_CLASSIFICATION,
                metrics=['bad1', 'bad2'],
            )
        self.assertIn("Unknown classification metric", str(context.exception))
        self.assertIn("bad1", str(context.exception))


class TestExampleConventions(unittest.TestCase):
    """
    Anti-regression tests to ensure representative examples follow
    the new evaluation API conventions and do not fall back to old patterns.
    """

    REPRESENTATIVE_EXAMPLES = [
        "decision_tree_classifier.py",
        "logistic_regression.py",
        "random_forest.py",
        "k_nearest_neighbors.py",
        "support_vector_machine.py",
        "linear_regression.py",
        "decision_tree_regressor.py",
        "ridge_regression.py",
        "k_means.py",
        "gaussian_mixture_model.py",
    ]

    EXAMPLES_DIR = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "mlfromscratch", "examples")
    )

    OLD_UTILS_METRICS_PATTERN = re.compile(
        r"^from\s+mlfromscratch\.utils\s+import\s+[^#\n]*\b("
        r"accuracy_score|"
        r"precision_score|"
        r"recall_score|"
        r"f1_score|"
        r"mean_squared_error|"
        r"mean_absolute_error|"
        r"r2_score|"
        r"silhouette_score|"
        r"evaluate|"
        r"print_evaluation_results"
        r")\b",
        re.MULTILINE,
    )

    HANDWRITTEN_ACCURACY_PATTERN = re.compile(
        r"np\.sum\s*\(\s*y_true\s*==\s*y_pred\s*[,\)]\s*/\s*len\s*\(",
        re.MULTILINE,
    )

    HANDWRITTEN_MSE_PATTERN = re.compile(
        r"np\.mean\s*\(\s*np\.power\s*\(\s*y_true\s*-\s*y_pred\s*,\s*2\s*\)",
        re.MULTILINE,
    )

    HANDWRITTEN_R2_PATTERN = re.compile(
        r"1\s*-\s*\(?\s*ss_res\s*/\s*ss_tot\s*\)?|"
        r"np\.sum\s*\(\s*np\.power\s*\([^)]*y_true\s*-\s*y_pred[^)]*\)\s*\)\s*"
        r"/\s*np\.sum\s*\(\s*np\.power\s*\([^)]*y_true\s*-\s*np\.mean",
        re.MULTILINE,
    )

    def _read_example(self, filename):
        filepath = os.path.join(self.EXAMPLES_DIR, filename)
        self.assertTrue(
            os.path.exists(filepath),
            f"Representative example not found: {filepath}",
        )
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()

    def test_examples_import_evaluation_from_evaluation_module(self):
        """
        Representative examples MUST import evaluate and
        print_evaluation_results from mlfromscratch.evaluation.
        """
        for filename in self.REPRESENTATIVE_EXAMPLES:
            with self.subTest(example=filename):
                source = self._read_example(filename)
                self.assertIn(
                    "from mlfromscratch.evaluation import",
                    source,
                    f"{filename} must import from mlfromscratch.evaluation",
                )
                self.assertIn(
                    "evaluate",
                    source,
                    f"{filename} must use evaluate() from evaluation module",
                )
                self.assertIn(
                    "print_evaluation_results",
                    source,
                    f"{filename} must use print_evaluation_results() "
                    "from evaluation module",
                )

    def test_examples_do_not_import_evaluation_from_utils(self):
        """
        Representative examples MUST NOT import evaluation metrics
        from mlfromscratch.utils (deprecated path).
        """
        for filename in self.REPRESENTATIVE_EXAMPLES:
            with self.subTest(example=filename):
                source = self._read_example(filename)
                match = self.OLD_UTILS_METRICS_PATTERN.search(source)
                self.assertIsNone(
                    match,
                    f"{filename} imports evaluation metric "
                    f"'{match.group(1) if match else ''}' from "
                    f"mlfromscratch.utils - use mlfromscratch.evaluation instead",
                )

    def test_examples_do_not_have_handwritten_accuracy(self):
        """
        Representative examples MUST NOT hand-write accuracy calculation;
        they should use evaluate() or accuracy_score() from evaluation.
        """
        for filename in self.REPRESENTATIVE_EXAMPLES:
            with self.subTest(example=filename):
                source = self._read_example(filename)
                self.assertIsNone(
                    self.HANDWRITTEN_ACCURACY_PATTERN.search(source),
                    f"{filename} contains hand-written accuracy calculation - "
                    f"use evaluate() or accuracy_score() instead",
                )

    def test_examples_do_not_have_handwritten_mse(self):
        """
        Representative examples MUST NOT hand-write MSE calculation;
        they should use evaluate() or mean_squared_error() from evaluation.
        """
        for filename in self.REPRESENTATIVE_EXAMPLES:
            with self.subTest(example=filename):
                source = self._read_example(filename)
                self.assertIsNone(
                    self.HANDWRITTEN_MSE_PATTERN.search(source),
                    f"{filename} contains hand-written MSE calculation - "
                    f"use evaluate() or mean_squared_error() instead",
                )

    def test_examples_do_not_have_handwritten_r2(self):
        """
        Representative examples MUST NOT hand-write R2 calculation;
        they should use evaluate() or r2_score() from evaluation.
        """
        for filename in self.REPRESENTATIVE_EXAMPLES:
            with self.subTest(example=filename):
                source = self._read_example(filename)
                self.assertIsNone(
                    self.HANDWRITTEN_R2_PATTERN.search(source),
                    f"{filename} contains hand-written R2 calculation - "
                    f"use evaluate() or r2_score() instead",
                )


class TestExampleExecution(unittest.TestCase):
    """
    End-to-end tests that execute representative examples and verify
    they actually call evaluate() and print_evaluation_results().
    These tests form a regression closure that prevents the examples
    from silently falling back to old patterns.
    """

    def _import_and_run(self, module_name):
        import importlib
        import sys
        import io
        import contextlib

        module_path = f"mlfromscratch.examples.{module_name}"

        if module_path in sys.modules:
            del sys.modules[module_path]

        for key in list(sys.modules.keys()):
            if key.startswith(module_path + "."):
                del sys.modules[key]

        import matplotlib
        matplotlib.use('Agg')

        stdout_capture = io.StringIO()
        with contextlib.redirect_stdout(stdout_capture):
            module = importlib.import_module(module_path)
            if hasattr(module, 'main'):
                module.main()

        return module, stdout_capture.getvalue()

    def test_classification_example_runs_and_uses_evaluation_api(self):
        """
        Classification example (logistic_regression) must complete successfully,
        print evaluation results, and use evaluate/print_evaluation_results.
        """
        module, output = self._import_and_run("logistic_regression")

        self.assertTrue(
            hasattr(module, 'evaluate'),
            "logistic_regression.py must import evaluate from evaluation",
        )
        self.assertTrue(
            hasattr(module, 'print_evaluation_results'),
            "logistic_regression.py must import print_evaluation_results from evaluation",
        )

        self.assertIn("Accuracy", output)
        self.assertIn("Precision", output)
        self.assertIn("Recall", output)
        self.assertIn("F1 Score", output)

    def test_regression_example_runs_and_uses_evaluation_api(self):
        """
        Regression example (linear_regression) must complete successfully,
        print evaluation results, and use evaluate/print_evaluation_results.
        """
        module, output = self._import_and_run("linear_regression")

        self.assertTrue(
            hasattr(module, 'evaluate'),
            "linear_regression.py must import evaluate from evaluation",
        )
        self.assertTrue(
            hasattr(module, 'print_evaluation_results'),
            "linear_regression.py must import print_evaluation_results from evaluation",
        )

        self.assertIn("Mean Squared Error", output)
        self.assertIn("Mean Absolute Error", output)
        self.assertIn("R2 Score", output)

    def test_clustering_example_runs_and_uses_evaluation_api(self):
        """
        Clustering example (k_means) must complete successfully,
        print evaluation results, and use evaluate/print_evaluation_results.
        """
        module, output = self._import_and_run("k_means")

        self.assertTrue(
            hasattr(module, 'evaluate'),
            "k_means.py must import evaluate from evaluation",
        )
        self.assertTrue(
            hasattr(module, 'print_evaluation_results'),
            "k_means.py must import print_evaluation_results from evaluation",
        )

        self.assertIn("Silhouette Score", output)

    def test_examples_import_from_evaluation_not_utils(self):
        """
        The evaluation functions imported by examples must come from
        mlfromscratch.evaluation, not from mlfromscratch.utils.
        """
        lr_module, _ = self._import_and_run("logistic_regression")
        reg_module, _ = self._import_and_run("linear_regression")
        km_module, _ = self._import_and_run("k_means")

        for name, module in [
            ("logistic_regression", lr_module),
            ("linear_regression", reg_module),
            ("k_means", km_module),
        ]:
            with self.subTest(example=name):
                self.assertTrue(
                    module.evaluate.__module__.startswith(
                        "mlfromscratch.evaluation"
                    ),
                    f"{name}.py's evaluate() must come from mlfromscratch.evaluation, "
                    f"not {module.evaluate.__module__}",
                )
                self.assertTrue(
                    module.print_evaluation_results.__module__.startswith(
                        "mlfromscratch.evaluation"
                    ),
                    f"{name}.py's print_evaluation_results() must come from "
                    f"mlfromscratch.evaluation, not "
                    f"{module.print_evaluation_results.__module__}",
                )


class TestDeprecationWarnings(unittest.TestCase):
    """
    Ensure that calling evaluation metrics from utils triggers
    a deprecation warning, steering users toward the evaluation module.
    """

    def test_utils_evaluate_emits_deprecation_on_call(self):
        """Calling utils.evaluate() should trigger deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import mlfromscratch.utils as utils_mod

            y_true = np.array([0, 1])
            y_pred = np.array([0, 1])
            utils_mod.evaluate(y_true, y_pred, task_type='classification')

            self.assertTrue(
                any(
                    issubclass(warning.category, DeprecationWarning)
                    and "evaluation" in str(warning.message).lower()
                    for warning in w
                ),
                "Calling evaluate() from mlfromscratch.utils should emit "
                "DeprecationWarning mentioning evaluation module",
            )

    def test_utils_accuracy_score_emits_deprecation_on_call(self):
        """Calling utils.accuracy_score() should trigger deprecation warning."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import mlfromscratch.utils as utils_mod

            y_true = np.array([0, 1])
            y_pred = np.array([0, 1])
            utils_mod.accuracy_score(y_true, y_pred)

            self.assertTrue(
                any(
                    issubclass(warning.category, DeprecationWarning)
                    for warning in w
                ),
                "Calling accuracy_score() from mlfromscratch.utils should "
                "emit DeprecationWarning",
            )

    def test_utils_mean_squared_error_still_works(self):
        """Backward compatibility: utils metrics should still function."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            from mlfromscratch.utils import mean_squared_error as utils_mse

            y_true = np.array([1.0, 2.0, 3.0])
            y_pred = np.array([1.0, 2.0, 3.0])
            self.assertEqual(utils_mse(y_true, y_pred), 0.0)

    def test_evaluation_module_functions_do_not_emit_deprecation(self):
        """Direct evaluation module usage should NOT trigger warnings."""
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")

            y_true = np.array([0, 1, 2])
            y_pred = np.array([0, 1, 2])
            accuracy_score(y_true, y_pred)
            evaluate(y_true, y_pred, task_type='classification')

            deprecation_warnings = [
                warning for warning in w
                if issubclass(warning.category, DeprecationWarning)
            ]
            self.assertEqual(
                len(deprecation_warnings), 0,
                "Using mlfromscratch.evaluation directly should not emit "
                "deprecation warnings",
            )


if __name__ == '__main__':
    unittest.main()
