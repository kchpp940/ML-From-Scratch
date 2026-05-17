from __future__ import division, print_function
import numpy as np


class TreeModelMixin(object):
    """Mixin providing unified feature importance functionality for tree-based models.

    All feature importance logic (fitted check, normalization, zero-gain handling)
    is centralized here. Subclasses must implement _get_unnormalized_importance()
    which returns raw importance scores and _check_fitted() for fitted state check.
    """

    @property
    def feature_importances_(self):
        """
        Return feature importances normalized to sum to 1.

        This property is the single entry point for feature importance across
        all tree-based models. It handles:
        - Fitted state validation
        - Normalization (sum to 1.0)
        - Zero-gain handling (returns uniform distribution or zeros)

        Returns:
            numpy.ndarray of shape (n_features,): normalized feature importance scores.
            All values are non-negative and sum to 1.0 (or 0.0 if no splits were made).

        Raises:
            AttributeError: If the model has not been fitted yet.
        """
        self._check_fitted()
        importances = self._get_unnormalized_importance()
        total = importances.sum()
        if total > 0:
            importances = importances / total
        else:
            importances = np.zeros_like(importances)
        return importances

    def _check_fitted(self):
        """Check if the model has been fitted.

        Subclasses must override this method to check their fitted state.

        Raises:
            AttributeError: If the model has not been fitted yet.
        """
        raise NotImplementedError("Subclasses must implement _check_fitted")

    def _get_unnormalized_importance(self):
        """Compute unnormalized feature importances.

        Subclasses must override this method to compute raw importance scores
        (e.g., sum of impurity reductions for each feature).

        Returns:
            numpy.ndarray of shape (n_features,): raw importance scores.
        """
        raise NotImplementedError("Subclasses must implement _get_unnormalized_importance")


class BoostingTreeMixin(TreeModelMixin):
    """Mixin for gradient boosting models that aggregate tree importances.

    Provides shared logic for computing feature importances from an ensemble
    of trees where each tree's contribution reflects its actual role in boosting.

    Subclasses must have:
    - self.n_features: number of features (set during fit)
    - self.trees: list of trained tree models
    - self.learning_rate: float, boosting learning rate
    """

    def _check_fitted(self):
        """Check if the model has been fitted by verifying n_features is set."""
        if getattr(self, 'n_features', None) is None:
            raise AttributeError("Model has not been fitted yet. Call 'fit' first.")

    def _get_unnormalized_importance(self):
        """Compute unnormalized feature importances by aggregating tree contributions.

        Each tree's importance is:
        1. Normalized per-tree (so each tree contributes equally regardless of depth)
        2. Weighted by learning_rate (reflecting its actual contribution to predictions)
        3. Averaged across trees (prevents n_estimators from scaling importance)
        """
        importances = np.zeros(self.n_features)
        n_trees = len(self.trees)
        if n_trees == 0:
            return importances

        for tree in self.trees:
            tree_imp = tree._get_unnormalized_importance()
            tree_total = tree_imp.sum()
            if tree_total > 0:
                tree_imp = tree_imp / tree_total
            importances += tree_imp * self.learning_rate

        importances /= n_trees
        return importances
