"""Test suite for unified feature importance functionality across all tree-based models.

This module tests the full training pipeline for DecisionTree, RandomForest,
GradientBoosting, and XGBoost, asserting:
- Return type is numpy.ndarray
- Shape matches n_features
- Values sum to 1.0 (normalized)
- All values are non-negative
- AttributeError raised when model not fitted
- Zero-gain scenario returns all-zero importances
- Consistent interface across all models
- RandomForest handles repeated feature indices correctly
- Example files use unified print_feature_importances
"""

from __future__ import division, print_function
import os
import ast
import numpy as np
import pytest
from sklearn import datasets
from mlfromscratch.utils import train_test_split, standardize
from mlfromscratch.supervised_learning import (
    ClassificationTree, RegressionTree,
    RandomForest,
    GradientBoostingClassifier, GradientBoostingRegressor,
    XGBoost
)
from mlfromscratch.supervised_learning.tree_base import TreeModelMixin


@pytest.fixture
def iris_data():
    """Load and return Iris dataset for classification tests."""
    data = datasets.load_iris()
    X, y = data.data, data.target
    return train_test_split(X, y, test_size=0.3, seed=42)


@pytest.fixture
def regression_data():
    """Create synthetic regression data where features 0 and 1 are most important."""
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = X[:, 0] + 2 * X[:, 1] + np.random.randn(100) * 0.1
    return train_test_split(X, y, test_size=0.3, seed=42)


@pytest.fixture
def zero_gain_data():
    """Data where no valid splits can be made (all X values identical)."""
    X = np.ones((10, 3))
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    return X, y


def assert_importance_valid(importances, n_features):
    """Standard assertions for valid feature importances."""
    assert isinstance(importances, np.ndarray), "feature_importances_ must be numpy.ndarray"
    assert importances.shape == (n_features,), f"Expected shape ({n_features},), got {importances.shape}"
    assert np.all(importances >= 0), "All importance values must be non-negative"
    assert abs(importances.sum() - 1.0) < 1e-6, f"Importances must sum to 1.0, got {importances.sum()}"


def assert_not_fitted_raises(model_cls, model_kwargs=None):
    """Assert that accessing feature_importances_ before fit raises AttributeError."""
    if model_kwargs is None:
        model_kwargs = {}
    model = model_cls(**model_kwargs)
    with pytest.raises(AttributeError, match="not been fitted"):
        _ = model.feature_importances_


def assert_zero_gain_returns_zeros(model, X, y):
    """Assert that a model with no valid splits returns all-zero importances."""
    model.fit(X, y)
    importances = model.feature_importances_
    assert importances.sum() == 0.0, f"Zero-gain scenario should sum to 0, got {importances.sum()}"
    assert np.all(importances == 0), "Zero-gain scenario should return all zeros"


# ============================================================================
# ClassificationTree Tests
# ============================================================================

class TestClassificationTree:
    """Full pipeline tests for ClassificationTree feature importance."""

    def test_full_pipeline(self, iris_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = iris_data
        clf = ClassificationTree()
        clf.fit(X_train, y_train)
        importances = clf.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(ClassificationTree)

    def test_zero_gain_returns_zeros(self, zero_gain_data):
        """Test all-zero importances when no splits possible."""
        X, y = zero_gain_data
        clf = ClassificationTree(min_samples_split=20)
        assert_zero_gain_returns_zeros(clf, X, y)


# ============================================================================
# RegressionTree Tests
# ============================================================================

class TestRegressionTree:
    """Full pipeline tests for RegressionTree feature importance."""

    def test_full_pipeline(self, regression_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = regression_data
        model = RegressionTree()
        model.fit(X_train, y_train)
        importances = model.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(RegressionTree)

    def test_feature_importances_relevance(self, regression_data):
        """Features 0 and 1 should be most important (y = X[:,0] + 2*X[:,1])."""
        X_train, X_test, y_train, y_test = regression_data
        model = RegressionTree()
        model.fit(X_train, y_train)
        imp = model.feature_importances_
        assert imp[0] > imp[2], "Feature 0 should be more important than feature 2"
        assert imp[1] > imp[2], "Feature 1 should be more important than feature 2"


# ============================================================================
# RandomForest Tests
# ============================================================================

class TestRandomForest:
    """Full pipeline tests for RandomForest feature importance."""

    def test_full_pipeline(self, iris_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = iris_data
        clf = RandomForest(n_estimators=10)
        clf.fit(X_train, y_train)
        importances = clf.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(RandomForest, {"n_estimators": 5})


# ============================================================================
# GradientBoostingClassifier Tests
# ============================================================================

class TestGradientBoostingClassifier:
    """Full pipeline tests for GradientBoostingClassifier feature importance."""

    def test_full_pipeline(self, iris_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = iris_data
        clf = GradientBoostingClassifier(n_estimators=10, learning_rate=0.5)
        clf.fit(X_train, y_train)
        importances = clf.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(GradientBoostingClassifier, {"n_estimators": 5})


# ============================================================================
# GradientBoostingRegressor Tests
# ============================================================================

class TestGradientBoostingRegressor:
    """Full pipeline tests for GradientBoostingRegressor feature importance."""

    def test_full_pipeline(self, regression_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = regression_data
        model = GradientBoostingRegressor(n_estimators=10, learning_rate=0.5)
        model.fit(X_train, y_train)
        importances = model.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(GradientBoostingRegressor, {"n_estimators": 5})


# ============================================================================
# XGBoost Tests
# ============================================================================

class TestXGBoost:
    """Full pipeline tests for XGBoost feature importance."""

    def test_full_pipeline(self, iris_data):
        """Test complete fit -> importance workflow with real data."""
        X_train, X_test, y_train, y_test = iris_data
        clf = XGBoost(n_estimators=10, learning_rate=0.1)
        clf.fit(X_train, y_train)
        importances = clf.feature_importances_
        assert_importance_valid(importances, X_train.shape[1])

    def test_not_fitted_raises(self):
        """Test AttributeError when accessing before fit."""
        assert_not_fitted_raises(XGBoost, {"n_estimators": 5})


# ============================================================================
# Cross-Model Consistency Tests
# ============================================================================

class TestConsistency:
    """Test that all models have consistent feature importance interface."""

    def test_all_models_return_ndarray(self, iris_data):
        """All tree-based models must return numpy.ndarray."""
        X_train, X_test, y_train, y_test = iris_data
        models = [
            ("ClassificationTree", ClassificationTree()),
            ("RandomForest", RandomForest(n_estimators=5)),
            ("GradientBoostingClassifier", GradientBoostingClassifier(n_estimators=5, learning_rate=0.5)),
            ("XGBoost", XGBoost(n_estimators=5, learning_rate=0.1)),
        ]
        for name, model in models:
            model.fit(X_train, y_train)
            imp = model.feature_importances_
            assert isinstance(imp, np.ndarray), f"{name} should return numpy.ndarray"

    def test_all_models_same_dtype(self, iris_data):
        """All models should return importances with the same dtype."""
        X_train, X_test, y_train, y_test = iris_data
        models = [
            ClassificationTree(),
            RandomForest(n_estimators=5),
            GradientBoostingClassifier(n_estimators=5, learning_rate=0.5),
            XGBoost(n_estimators=5, learning_rate=0.1),
        ]
        dtypes = []
        for model in models:
            model.fit(X_train, y_train)
            dtypes.append(model.feature_importances_.dtype)
        assert all(d == dtypes[0] for d in dtypes), f"All models should have same dtype, got {dtypes}"

    def test_all_models_normalized(self, iris_data):
        """All models should return importances that sum to 1.0."""
        X_train, X_test, y_train, y_test = iris_data
        models = [
            ("ClassificationTree", ClassificationTree()),
            ("RandomForest", RandomForest(n_estimators=5)),
            ("GradientBoostingClassifier", GradientBoostingClassifier(n_estimators=5, learning_rate=0.5)),
            ("XGBoost", XGBoost(n_estimators=5, learning_rate=0.1)),
        ]
        for name, model in models:
            model.fit(X_train, y_train)
            imp = model.feature_importances_
            total = imp.sum()
            assert abs(total - 1.0) < 1e-6, f"{name} importances sum to {total}, expected 1.0"


# ============================================================================
# TreeModelMixin Boundary Tests
# ============================================================================

class _TestTreeModel(TreeModelMixin):
    """Minimal concrete subclass for testing TreeModelMixin directly."""

    def __init__(self, n_features=None, unnormalized_importance=None):
        self._n_features = n_features
        self._unnormalized_importance = unnormalized_importance

    def _check_fitted(self):
        if self._n_features is None:
            raise AttributeError("Model has not been fitted yet. Call 'fit' first.")

    def _get_unnormalized_importance(self):
        return self._unnormalized_importance.copy()


class TestTreeModelMixinBoundary:
    """Direct boundary tests for TreeModelMixin behavior."""

    def test_not_fitted_raises_attribute_error(self):
        """Accessing feature_importances_ before fit raises AttributeError."""
        model = _TestTreeModel()
        with pytest.raises(AttributeError, match="not been fitted"):
            _ = model.feature_importances_

    def test_zero_gain_returns_all_zeros(self):
        """When all unnormalized importances are zero, return all zeros."""
        n_features = 4
        model = _TestTreeModel(
            n_features=n_features,
            unnormalized_importance=np.zeros(n_features)
        )
        importances = model.feature_importances_
        assert importances.shape == (n_features,)
        assert np.all(importances == 0.0)
        assert importances.sum() == 0.0

    def test_normalization_sums_to_one(self):
        """Unnormalized importances are correctly normalized to sum to 1.0."""
        model = _TestTreeModel(
            n_features=3,
            unnormalized_importance=np.array([1.0, 2.0, 1.0])
        )
        importances = model.feature_importances_
        assert abs(importances.sum() - 1.0) < 1e-6
        assert abs(importances[0] - 0.25) < 1e-6
        assert abs(importances[1] - 0.5) < 1e-6
        assert abs(importances[2] - 0.25) < 1e-6

    def test_returns_numpy_ndarray(self):
        """feature_importances_ always returns numpy.ndarray."""
        model = _TestTreeModel(
            n_features=3,
            unnormalized_importance=np.array([1.0, 2.0, 1.0])
        )
        importances = model.feature_importances_
        assert isinstance(importances, np.ndarray)

    def test_non_negative_values(self):
        """Normalized importances are always non-negative."""
        model = _TestTreeModel(
            n_features=4,
            unnormalized_importance=np.array([0.5, 0.3, 0.2, 0.0])
        )
        importances = model.feature_importances_
        assert np.all(importances >= 0.0)

    def test_single_feature_importance(self):
        """Single feature with importance should get 1.0 after normalization."""
        model = _TestTreeModel(
            n_features=3,
            unnormalized_importance=np.array([0.0, 5.0, 0.0])
        )
        importances = model.feature_importances_
        assert abs(importances[1] - 1.0) < 1e-6
        assert importances[0] == 0.0
        assert importances[2] == 0.0


# ============================================================================
# RandomForest Regression Tests
# ============================================================================

class TestRandomForestRegression:
    """Regression tests for RandomForest specific edge cases."""

    def test_repeated_feature_indices_accumulate_correctly(self):
        """When feature_indices has repeats, importance accumulates to original features.

        With new averaging logic:
        - Each tree's importance is first normalized (sum=1)
        - Then mapped back to original features
        - Then averaged across trees

        Tree 1: unnormalized [1,2,3] → normalized [1/6, 2/6, 3/6]
          Maps to orig: [0, 2, 2] → orig[0]=1/6, orig[2]=2/6+3/6=5/6
        Tree 2: unnormalized [4,5,6] → normalized [4/15, 5/15, 6/15]
          Maps to orig: [1, 1, 3] → orig[1]=4/15+5/15=9/15, orig[3]=6/15
        Average: [(1/6)/2, (9/15)/2, (5/6)/2, (6/15)/2]
        """
        rf = RandomForest(n_estimators=2)
        rf.n_features = 4

        mock_tree_1 = ClassificationTree()
        mock_tree_1.n_features = 3
        mock_tree_1.feature_indices = np.array([0, 2, 2])
        mock_tree_1._get_unnormalized_importance = lambda: np.array([1.0, 2.0, 3.0])

        mock_tree_2 = ClassificationTree()
        mock_tree_2.n_features = 3
        mock_tree_2.feature_indices = np.array([1, 1, 3])
        mock_tree_2._get_unnormalized_importance = lambda: np.array([4.0, 5.0, 6.0])

        rf.trees = [mock_tree_1, mock_tree_2]

        importances = rf._get_unnormalized_importance()

        assert importances.shape == (4,)
        assert abs(importances[0] - (1/6)/2) < 1e-6
        assert abs(importances[1] - (9/15)/2) < 1e-6
        assert abs(importances[2] - (5/6)/2) < 1e-6
        assert abs(importances[3] - (6/15)/2) < 1e-6

    def test_normalized_importance_with_repeated_indices(self):
        """Test full normalization pipeline with repeated feature indices.

        Tree: unnormalized [1,1,2,1] → normalized [0.2, 0.2, 0.4, 0.2]
        Maps to orig: [0, 0, 1, 2] → orig[0]=0.4, orig[1]=0.4, orig[2]=0.2
        After dividing by n_trees=1 → same values
        After final normalization (already sum=1) → same values
        """
        rf = RandomForest(n_estimators=1)
        rf.n_features = 3

        mock_tree = ClassificationTree()
        mock_tree.n_features = 4
        mock_tree.feature_indices = np.array([0, 0, 1, 2])
        mock_tree._get_unnormalized_importance = lambda: np.array([1.0, 1.0, 2.0, 1.0])

        rf.trees = [mock_tree]

        importances = rf.feature_importances_

        assert importances.shape == (3,)
        assert abs(importances.sum() - 1.0) < 1e-6
        assert abs(importances[0] - 0.4) < 1e-6
        assert abs(importances[1] - 0.4) < 1e-6
        assert abs(importances[2] - 0.2) < 1e-6

    def test_feature_subset_mapping_preserved(self, iris_data):
        """Each tree's local feature indices map back to original indices correctly.

        Uses real training but with fewer trees for speed.
        """
        X_train, X_test, y_train, y_test = iris_data

        rf = RandomForest(n_estimators=10, max_features=2)
        rf.fit(X_train, y_train)

        importances = rf.feature_importances_

        assert importances.shape == (X_train.shape[1],)
        assert abs(importances.sum() - 1.0) < 1e-6
        assert np.all(importances >= 0)


# ============================================================================
# Example File Consistency Tests
# ============================================================================

class TestExampleConsistency:
    """Test that example files use unified feature importance printing."""

    EXAMPLE_FILES = [
        "decision_tree_classifier.py",
        "decision_tree_regressor.py",
        "random_forest.py",
        "gradient_boosting_classifier.py",
        "gradient_boosting_regressor.py",
        "xgboost.py",
    ]

    @pytest.fixture
    def examples_dir(self):
        return os.path.join(os.path.dirname(__file__), "..", "mlfromscratch", "examples")

    def test_all_example_files_exist(self, examples_dir):
        """All expected example files should exist."""
        for fname in self.EXAMPLE_FILES:
            fpath = os.path.join(examples_dir, fname)
            assert os.path.exists(fpath), f"Example file missing: {fname}"

    def test_no_direct_feature_importances_print(self, examples_dir):
        """No example should directly print feature_importances_; use print_feature_importances."""
        for fname in self.EXAMPLE_FILES:
            fpath = os.path.join(examples_dir, fname)
            with open(fpath, "r") as f:
                content = f.read()

            assert "feature_importances_" not in content, (
                f"{fname} should not reference feature_importances_ directly. "
                f"Use print_feature_importances() instead."
            )

    def test_all_use_print_feature_importances(self, examples_dir):
        """All examples should import and call print_feature_importances."""
        for fname in self.EXAMPLE_FILES:
            fpath = os.path.join(examples_dir, fname)
            with open(fpath, "r") as f:
                content = f.read()

            assert "print_feature_importances" in content, (
                f"{fname} should use print_feature_importances() for output"
            )

    def test_print_feature_importances_imported(self, examples_dir):
        """print_feature_importances should be imported from utils in each example."""
        for fname in self.EXAMPLE_FILES:
            fpath = os.path.join(examples_dir, fname)
            with open(fpath, "r") as f:
                source = f.read()

            tree = ast.parse(source)
            has_import = False
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.module and "utils" in node.module:
                        for alias in node.names:
                            if alias.name == "print_feature_importances":
                                has_import = True
                                break
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if "print_feature_importances" in alias.name:
                            has_import = True
                            break

            assert has_import, (
                f"{fname} should import print_feature_importances from mlfromscratch.utils"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
