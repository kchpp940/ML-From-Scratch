from __future__ import division, print_function
import sys
import os
import math
import random
from sklearn import datasets
import numpy as np

from mlfromscratch.unsupervised_learning import GaussianMixtureModel
from mlfromscratch.utils import Plot
from mlfromscratch.evaluation import evaluate, print_evaluation_results


def main():
    # Load the dataset
    X, y = datasets.make_blobs()

    # Cluster the data
    clf = GaussianMixtureModel(k=3)
    y_pred = clf.predict(X)

    # Evaluate clustering
    results = evaluate(X=X, labels=y_pred, task_type='clustering')
    print_evaluation_results(results, title="GMM Clustering Results")

    p = Plot()
    p.plot_in_2d(X, y_pred, title="GMM Clustering")
    p.plot_in_2d(X, y, title="Actual Clustering")


if __name__ == "__main__":
    main()