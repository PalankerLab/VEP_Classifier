import numpy as np
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler


class SklearnClassifier:
    """Shared CV / train-test logic of the classical baselines (SVM, LDA, RandomForest).

    Features are standardised on the training data. With tune=True the
    hyperparameters in param_grid are chosen by an inner CV on the training
    data only (nested CV), so neither the outer test fold nor an external
    test set is used for model selection.
    """
    DEFAULT_PARAM_GRID = {}

    def __init__(self, random_state=42, tune=False, param_grid=None, inner_cv=3):
        self.random_state = random_state
        self.tune = tune
        self.param_grid = param_grid or self.DEFAULT_PARAM_GRID
        self.inner_cv = inner_cv
        self.scaler = StandardScaler()

    def _base_estimator(self, n_classes):
        raise NotImplementedError

    def _make_estimator(self, n_classes):
        estimator = self._base_estimator(n_classes)
        if not self.tune:
            return estimator
        inner = StratifiedKFold(n_splits=self.inner_cv, shuffle=True, random_state=self.random_state)
        return GridSearchCV(estimator, self.param_grid, scoring="balanced_accuracy", cv=inner, n_jobs=-1)

    def _fit_predict(self, X_train, y_train, X_test):
        model = self._make_estimator(len(np.unique(y_train)))
        model.fit(self.scaler.fit_transform(X_train), y_train)
        return model, model.predict(self.scaler.transform(X_test))

    def fit_cv(self, X, y, n_splits):
        """Stratified k-fold CV. Returns the pooled (y_true, y_pred), in fold order."""
        X, y = np.asarray(X), np.asarray(y)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        y_true, y_pred = [], []
        for train_idx, test_idx in cv.split(X, y):
            _, preds = self._fit_predict(X[train_idx], y[train_idx], X[test_idx])
            y_true.extend(y[test_idx])
            y_pred.extend(preds)
        return np.array(y_true), np.array(y_pred)

    def fit_train_val(self, X, y, X_val, y_val):
        """Train on (X, y) and predict X_val. Returns (y_val, y_pred, model, None), like CNN1D.fit_train_val."""
        model, preds = self._fit_predict(np.asarray(X), np.asarray(y), np.asarray(X_val))
        return np.asarray(y_val), preds, model, None

    def predict(self, model, X):
        return model.predict(self.scaler.transform(np.asarray(X)))
