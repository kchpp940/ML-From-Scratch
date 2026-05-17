from __future__ import division, print_function
import numpy as np


class TreeModelMixin(object):
    """Mixin providing unified feature importance functionality for tree-based models.

    Subclasses must implement _get_unnormalized_importance() which returns
    raw importance scores (e.g., sum of impurity reductions).
    """

    @property
    def feature_importances_(self):
        """
        Return feature importances normalized to sum to 1.

        Returns:
            numpy.ndarray of shape (n_features,): normalized feature importance scores.
            All values are non-negative and sum to 1.0.

        Raises:
            AttributeError: If the model has not been fitted yet.
        """
        importances = self._get_unnormalized_importance()
        total = importances.sum()
        if total > 0:
            importances = importances / total
        return importances

    def _get_unnormalized_importance(self):
        """Compute unnormalized feature importances.

        Subclasses must override this method.

        Returns:
            numpy.ndarray of shape (n_features,): raw importance scores.

        Raises:
            AttributeError: If the model has not been fitted yet.
        """
        raise NotImplementedError("Subclasses must implement _get_unnormalized_importance")


class BoostingTreeMixin(TreeModelMixin):
    """Mixin for gradient boosting models that aggregate tree importances.

    Provides shared logic for computing feature importances from an ensemble
    of trees where each tree's contribution is weighted by the learning rate.

    Subclasses must have:
    - self.n_features: number of features (set during fit)
    - self.trees: list of trained tree models
    - self.learning_rate: float, boosting learning rate
    """

    def _get_unnormalized_importance(self):
        """Compute unnormalized feature importances by aggregating tree importances.

        Each tree's importance is weighted by the learning rate used in boosting.
        """
        if getattr(self, 'n_features', None) is None:
            raise AttributeError("Model has not been fitted yet. Call 'fit' first.")
        importances = np.zeros(self.n_features)
        for tree in self.trees:
            importances += tree._get_unnormalized_importance() * self.learning_rate
        return importances
