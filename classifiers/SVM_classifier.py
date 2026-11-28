from sklearn.svm import SVC

from classifiers.base import SklearnClassifier


class SVM(SklearnClassifier):
    """RBF SVM with balanced class weights; C=1, gamma="scale" unless tuned."""
    DEFAULT_PARAM_GRID = {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", 0.01, 0.001],
    }

    def _base_estimator(self, n_classes):
        return SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                   decision_function_shape="ovr", random_state=self.random_state)
