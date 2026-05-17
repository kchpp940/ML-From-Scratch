from __future__ import print_function, division
import numpy as np
import math
from mlfromscratch.utils import make_diagonal, Plot, HistoryMixin, accuracy_score
from mlfromscratch.deep_learning.activation_functions import Sigmoid


class LogisticRegression(HistoryMixin):
    """ Logistic Regression classifier.
    Parameters:
    -----------
    learning_rate: float
        The step length that will be taken when following the negative gradient during
        training.
    gradient_descent: boolean
        True or false depending if gradient descent should be used when training. If
        false then we use batch optimization by least squares.
    """
    def __init__(self, learning_rate=.1, gradient_descent=True):
        self.param = None
        self.learning_rate = learning_rate
        self.gradient_descent = gradient_descent
        self.sigmoid = Sigmoid()

    def _initialize_parameters(self, X):
        n_features = np.shape(X)[1]
        # Initialize parameters between [-1/sqrt(N), 1/sqrt(N)]
        limit = 1 / math.sqrt(n_features)
        self.param = np.random.uniform(-limit, limit, (n_features,))

    def fit(self, X, y, n_iterations=4000):
        self._initialize_parameters(X)
        self._reset_history()
        # Tune parameters for n iterations
        for i in range(n_iterations):
            # Make a new prediction
            y_pred_prob = self.sigmoid(X.dot(self.param))
            if self.gradient_descent:
                # Move against the gradient of the loss function with
                # respect to the parameters to minimize the loss
                self.param -= self.learning_rate * -(y - y_pred_prob).dot(X)
            else:
                # Make a diagonal matrix of the sigmoid gradient column vector
                diag_gradient = make_diagonal(self.sigmoid.gradient(X.dot(self.param)))
                # Batch opt:
                self.param = np.linalg.pinv(X.T.dot(diag_gradient).dot(X)).dot(X.T).dot(diag_gradient.dot(X).dot(self.param) + y - y_pred_prob)
            
            # Calculate metrics
            y_pred = np.round(y_pred_prob).astype(int)
            accuracy = accuracy_score(y, y_pred)
            # Cross-entropy loss
            eps = 1e-15
            y_pred_prob_clipped = np.clip(y_pred_prob, eps, 1 - eps)
            loss = -np.mean(y * np.log(y_pred_prob_clipped) + (1 - y) * np.log(1 - y_pred_prob_clipped))
            
            # Record training history
            self._record_epoch(
                loss=loss,
                accuracy=accuracy,
                learning_rate=self.learning_rate
            )

    def predict(self, X):
        y_pred = np.round(self.sigmoid(X.dot(self.param))).astype(int)
        return y_pred
