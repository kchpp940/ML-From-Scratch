from __future__ import division, print_function
import numpy as np
from sklearn import datasets
from mlfromscratch.utils import train_test_split, Plot
from mlfromscratch.evaluation import evaluate, print_evaluation_results
from mlfromscratch.supervised_learning import RandomForest

def main():
    data = datasets.load_digits()
    X = data.data
    y = data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, seed=2)

    clf = RandomForest(n_estimators=100)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    results = evaluate(y_test, y_pred, task_type='classification')
    print_evaluation_results(results, title="Random Forest Results")
    accuracy = results['accuracy']
    print ("Feature importances (top 10):", clf.feature_importances_[:10])

    Plot().plot_in_2d(X_test, y_pred, title="Random Forest", accuracy=accuracy, legend_labels=data.target_names)


if __name__ == "__main__":
    main()
