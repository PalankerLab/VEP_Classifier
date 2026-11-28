import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from classifiers.base import SklearnClassifier


class LDA(SklearnClassifier):
    """LDA with uniform class priors.

    LDA has no class_weight; uniform priors are its equivalent of the
    class_weight="balanced" used by the other models, so it does not favour
    the majority class. Tuning selects the shrinkage of the lsqr solver.
    """
    DEFAULT_PARAM_GRID = {
        "shrinkage": [None, "auto", 0.1, 0.5, 0.9],
    }

    def _base_estimator(self, n_classes):
        priors = np.full(n_classes, 1.0 / n_classes)
        # shrinkage is only supported by the lsqr / eigen solvers
        return LinearDiscriminantAnalysis(solver="lsqr" if self.tune else "svd", priors=priors)
