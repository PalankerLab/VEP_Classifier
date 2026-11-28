from sklearn.ensemble import RandomForestClassifier

from classifiers.base import SklearnClassifier


class RandomForest(SklearnClassifier):
    """Random forest with balanced class weights; sklearn defaults unless tuned."""
    DEFAULT_PARAM_GRID = {
        "n_estimators": [100, 300],
        "max_depth": [None, 10, 20],
        "min_samples_leaf": [1, 2, 5],
    }

    def _base_estimator(self, n_classes):
        # When tuning, GridSearchCV runs in parallel, so each forest stays single-threaded
        return RandomForestClassifier(class_weight="balanced", random_state=self.random_state,
                                      n_jobs=1 if self.tune else -1)
