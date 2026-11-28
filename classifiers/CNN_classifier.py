import os
import logging
import warnings
from core import config

# Must be set before TensorFlow is imported
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # errors only
os.environ['PYTHONHASHSEED'] = str(42)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

import numpy as np
import random
import pandas as pd
import tensorflow as tf
import json
import pickle
from datetime import datetime

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from tensorflow.keras import backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Flatten,
    Dense, Dropout
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.regularizers import l2
from tensorflow.keras.initializers import GlorotUniform, Zeros

warnings.filterwarnings('ignore')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


class CNN1D:
    """1D CNN classifier: k-fold CV, train/test, leave-one-group-out CV, Integrated Gradients, saving/loading."""

    def __init__(
        self,
        random_state=42,
        learning_rate=config.LR,
        regularization="l2",  # None, "l2" or "early_stopping"
        l2_lambda=config.L2_LAMBDA,
        dropout_rate=config.DROPOUT,
        patience=20,          # early stopping only
    ):
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.patience = patience

        self.scaler = StandardScaler()
        self.label_encoder = None
        self.label_decoder = None

        self.regularization = regularization
        self.l2_lambda = l2_lambda
        self.dropout_rate = dropout_rate

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    def _kernel_regularizer(self):
        if self.regularization == "l2":
            return l2(self.l2_lambda)
        return None
    
    def _build_model(self, input_shape, n_classes):
        kr = self._kernel_regularizer()
        
        kernel_init = GlorotUniform(seed=self.random_state)
        bias_init = Zeros()
        
        model = Sequential([
            Input(shape=input_shape),
            Conv1D(
                16, 5,
                padding="same",
                activation="relu",
                kernel_regularizer=kr,
                kernel_initializer=kernel_init,
                bias_initializer=bias_init,
            ),
            MaxPooling1D(2),
            Conv1D(
                32, 3,
                padding="same",
                activation="relu",
                kernel_regularizer=kr,
                kernel_initializer=kernel_init,
                bias_initializer=bias_init,
            ),
            MaxPooling1D(2),
            Flatten(),
            Dense(
                32,
                activation="relu",
                kernel_regularizer=kr,
                kernel_initializer=kernel_init,
                bias_initializer=bias_init,
            ),
            Dropout(self.dropout_rate, seed=self.random_state),
            Dense(
                n_classes,
                activation="softmax",
                kernel_initializer=kernel_init,
                bias_initializer=bias_init,
            ),
        ])
        model.compile(
            optimizer=Adam(self.learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model


    # ------------------------------------------------------------------
    # Encoding / preprocessing
    # ------------------------------------------------------------------
    def _encode_labels(self, y):
        if self.label_encoder is None:
            enc = pd.Series(y).astype("category")
            self.label_encoder = enc.cat.categories
            self.label_decoder = dict(enumerate(self.label_encoder))
            return enc.cat.codes.values
        return pd.Series(y).map(
            {c: i for i, c in enumerate(self.label_encoder)}
        ).values

    def _prepare_X(self, X, fit=False):
        if fit:
            X = self.scaler.fit_transform(X)
        else:
            X = self.scaler.transform(X)
        return np.expand_dims(X, axis=-1)
    

    def _as_array(self, X):
        return np.asarray(X)

    def _class_weights(self, y):
        weights = compute_class_weight(
            class_weight="balanced",
            classes=np.unique(y),
            y=y,
        )
        return dict(enumerate(weights))

    def _callbacks(self):
        callbacks = []
        if self.regularization == "early_stopping":
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            )
        return callbacks

    # ------------------------------------------------------------------
    # Core training step
    # ------------------------------------------------------------------
    def _fit_once(self, X_train, y_train, X_val=None, y_val=None, epochs=50, batch_size=16, n_classes=None):
        K.clear_session()
        
        tf.random.set_seed(self.random_state)
        np.random.seed(self.random_state)
        
        if n_classes is None:
            n_classes = len(np.unique(y_train))

        X_train = self._prepare_X(X_train, fit=True)
        y_train_cat = to_categorical(y_train, n_classes)

        model = self._build_model(X_train.shape[1:], n_classes)

        fit_kwargs = dict(
            epochs=epochs,
            batch_size=batch_size,
            class_weight=self._class_weights(y_train),
            callbacks=self._callbacks(),
            verbose=0,
        )

        # Only add validation if provided
        if X_val is not None and y_val is not None:
            X_val = self._prepare_X(X_val, fit=False)
            y_val_cat = to_categorical(y_val, n_classes)
            fit_kwargs["validation_data"] = (X_val, y_val_cat)

        history = model.fit(X_train, y_train_cat, **fit_kwargs)

        if self.regularization == "early_stopping":
            print(f"Stopped at val accuracy: {history.history['val_accuracy'][-1]:.4f} at epoch {len(history.history['val_accuracy'])}")
        return model, history

    # ------------------------------------------------------------------
    # Cross-validation
    # ------------------------------------------------------------------
    def _summarize(self, values):
        values = np.asarray(values, dtype=float)
        return {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),   # sample SD across folds
            "per_fold": values,
        }
    
    def fit_cv(self, X, y, epochs=50, batch_size=16, n_splits=10):
        X = self._as_array(X)
        y_codes = self._encode_labels(y)

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        # pooled predictions (for confusion matrix etc.)
        y_true_all, y_pred_all = [], []

        # per-fold metrics (for mean ± SD)
        fold_acc = []
        fold_balacc = []
        fold_f1 = []

        for fold, (tr, te) in enumerate(cv.split(X, y_codes), 1):
            model, _ = self._fit_once(
                X[tr], y_codes[tr],
                X[te], y_codes[te],
                epochs, batch_size,
            )

            preds = np.argmax(
                model.predict(self._prepare_X(X[te], fit=False), verbose=0),
                axis=1
            )

            y_true_fold = y_codes[te]
            y_pred_fold = preds

            # store pooled for later confusion matrix etc.
            y_true_all.extend(y_true_fold)
            y_pred_all.extend(y_pred_fold)

            # fold metrics
            fold_acc.append(accuracy_score(y_true_fold, y_pred_fold))
            fold_balacc.append(balanced_accuracy_score(y_true_fold, y_pred_fold))
            fold_f1.append(f1_score(y_true_fold, y_pred_fold, average="weighted"))

        cv_summary = {
            "accuracy": self._summarize(fold_acc),
            "balanced_accuracy": self._summarize(fold_balacc),
            "f1": self._summarize(fold_f1),
        }

        return self.decode(y_true_all), self.decode(y_pred_all), cv_summary


    # ------------------------------------------------------------------
    # Train / validation split
    # ------------------------------------------------------------------
    def _balanced_train_test_split(self, X, y, val_size=0.1):
        np.random.seed(self.random_state)
        n_classes = len(np.unique(y))
        N = int(len(X)*val_size)
        k_per_class = int(N // n_classes)
        val_indices = []
        train_indices = []

        for class_id in np.unique(y):
            class_indices = np.where(y == class_id)[0]
            np.random.shuffle(class_indices)

            test_cls = class_indices[:k_per_class]
            train_cls = class_indices[k_per_class:]

            val_indices.extend(test_cls)
            train_indices.extend(train_cls)
            
        val_indices = np.array(val_indices)
        train_indices = np.array(train_indices)

        X_train, X_test = X[train_indices], X[val_indices]
        y_train, y_test = y[train_indices], y[val_indices]
        return X_train, X_test, y_train, y_test
    

    def fit_train_val(
        self, X, y,
        X_val=None, y_val=None,
        epochs=25, batch_size=8,
        val_split = True,
        val_size=0.2,
        compute_ig=False, ig_steps=50,
    ):
        X = self._as_array(X)
        y_codes = self._encode_labels(y)

        assert not (compute_ig and not val_split), "To compute IG, validation split must be used."
        assert not (self.regularization == "early_stopping" and not val_split), "To use early stopping, validation split must be used."

        if val_split:
            external_val = X_val is not None and y_val is not None

            if not external_val:
                # Balanced holdout from the training data, monitored during training
                X_train, X_val, y_train, y_val = self._balanced_train_test_split(
                    X, y_codes, val_size=val_size
                )
                X_monitor, y_monitor = X_val, y_val
            else:
                # External test set (e.g. another condition): train on all of (X, y) and only
                # predict it. It is not passed to model.fit, so it cannot influence training;
                # early stopping monitors a holdout of the training data instead.
                X_train = X
                y_train = y_codes
                X_val = self._as_array(X_val)
                y_val = self._encode_labels(y_val)

                if self.regularization == "early_stopping":
                    X_train, X_monitor, y_train, y_monitor = self._balanced_train_test_split(
                        X_train, y_train, val_size=val_size
                    )
                else:
                    X_monitor, y_monitor = None, None

            model, _ = self._fit_once(
                X_train, y_train,
                X_monitor, y_monitor,
                epochs, batch_size,
            )

            # --- Validation prediction ---
            X_val_prepared = self._prepare_X(X_val, fit=False)
            probs = model.predict(X_val_prepared, verbose=0)
            pred_codes = np.argmax(probs, axis=1)

            # --- Integrated Gradients (optional) ---
            ig_attributions = None
            if compute_ig:
                ig_attributions = []
                for i in range(len(X_val)):
                    x_raw = X_val[i]                 # shape (T,)
                    target_class = pred_codes[i]     # explain the predicted class

                    ig = self.integrated_gradients(
                        model=model,
                        x=x_raw,
                        target_class=target_class,
                        steps=ig_steps,
                    )
                    ig_attributions.append(ig)

                ig_attributions = np.stack(ig_attributions)  # (N_val, T)
                
            return (
                self.decode(y_val),
                self.decode(pred_codes),
                model,
                ig_attributions,
            )

        else:   # train on all data
            model, _ = self._fit_once(
                X, y_codes,
                X_val=None, y_val=None,
                epochs=epochs,
                batch_size=batch_size,
            )

            return None, None, model, None


    # ------------------------------------------------------------------
    # Leave-one-group-out cross-validation
    # ------------------------------------------------------------------
    def fit_leave_one_animal_out(self, X, y, groups, epochs=50, batch_size=16):
        """
        Leave-one-group-out cross-validation.

        For each unique group (animal, or condition for LoCo), trains on all
        other groups and evaluates on the held-out one.

        Parameters
        ----------
        groups : array-like
            One group ID per sample.

        Returns
        -------
        results : dict with keys
            "per_animal"  – dict {animal_id: {"n_trials": int,
                                               "acc": float,
                                               "bal_acc": float,
                                               "f1": float}}
            "mean_by_animal" – {"acc", "bal_acc", "f1"} averaged over animals
            "mean_by_trial"  – {"acc", "bal_acc", "f1"} averaged over all trials
                               (= pooled predictions across all held-out folds)
        """
        X = self._as_array(X)
        y_codes = self._encode_labels(y)
        n_classes = len(np.unique(y_codes))

        animals = np.asarray(groups)
        unique_animals = sorted(set(animals))

        per_animal = {}
        y_true_all, y_pred_all = [], []

        for animal in unique_animals:
            test_mask  = animals == animal
            train_mask = ~test_mask

            if train_mask.sum() == 0 or test_mask.sum() == 0:
                print(f"Skipping animal {animal}: insufficient data.")
                continue

            model, _ = self._fit_once(
                X[train_mask], y_codes[train_mask],
                X[test_mask],  y_codes[test_mask],
                epochs, batch_size,
                n_classes=n_classes,
            )

            preds = np.argmax(
                model.predict(self._prepare_X(X[test_mask], fit=False), verbose=0),
                axis=1,
            )

            y_true = y_codes[test_mask]
            y_true_all.extend(y_true)
            y_pred_all.extend(preds)

            per_animal[animal] = {
                "n_trials":  int(test_mask.sum()),
                "acc":       float(accuracy_score(y_true, preds)),
                "bal_acc":   float(balanced_accuracy_score(y_true, preds)),
                "f1":        float(f1_score(y_true, preds, average="weighted")),
            }

        y_true_all = np.array(y_true_all)
        y_pred_all = np.array(y_pred_all)

        mean_by_animal = {
            "acc":     float(np.mean([v["acc"]     for v in per_animal.values()])),
            "bal_acc": float(np.mean([v["bal_acc"] for v in per_animal.values()])),
            "f1":      float(np.mean([v["f1"]      for v in per_animal.values()])),
        }
        mean_by_trial = {
            "acc":     float(accuracy_score(y_true_all, y_pred_all)),
            "bal_acc": float(balanced_accuracy_score(y_true_all, y_pred_all)),
            "f1":      float(f1_score(y_true_all, y_pred_all, average="weighted")),
        }

        return {
            "per_animal":      per_animal,
            "mean_by_animal":  mean_by_animal,
            "mean_by_trial":   mean_by_trial,
            "y_true":          self.decode(y_true_all),   # pooled across folds
            "y_pred":          self.decode(y_pred_all),
        }

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict(self, model, X, verbose=True):
        if verbose:
            print("Predicting...")
        X = self._as_array(X)
        X = self._prepare_X(X, fit=False)
        preds = np.argmax(model.predict(X, verbose="auto" if verbose else 0), axis=1)
        return self.decode(preds)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def decode(self, y_codes):
        return np.array([self.label_decoder[i] for i in y_codes])


    def integrated_gradients(
        self,
        model,
        x,                  # shape (T,)
        target_class,
        baseline=None,
        steps=128,
        return_delta=False):
        """
        Integrated Gradients for a single 1D sample.

        ``x`` and ``baseline`` are given in the space of the preprocessed signal
        (after DWT + min-max normalisation, i.e. what get_data returns). The
        StandardScaler fitted during training is applied *inside* the gradient
        path, so the model sees exactly the inputs it was trained on and the
        attributions refer to the preprocessed signal plotted in the figures.

        Parameters
        ----------
        baseline : None, scalar or array of shape (T,)
            Reference input, same space as ``x``. None -> all zeros. A scalar
            is broadcast to a flat line.
        steps : int
            Number of intervals of the straight-line path (trapezoidal rule).
        return_delta : bool
            Also return the completeness error
            sum(IG) - (F(x) - F(baseline)); close to 0 when ``steps`` is
            large enough.

        Returns
        -------
        ig : ndarray (T,)            (and delta : float if return_delta)
        """
        x = np.asarray(x, dtype=np.float32)
        if baseline is None:
            baseline = np.zeros_like(x)
        baseline = np.broadcast_to(np.asarray(baseline, dtype=np.float32), x.shape)

        mean = tf.constant(self.scaler.mean_, dtype=tf.float32)
        scale = tf.constant(self.scaler.scale_, dtype=tf.float32)

        x_t = tf.constant(x)
        b_t = tf.constant(baseline)
        alphas = tf.linspace(0.0, 1.0, steps + 1)[:, None]          # (steps+1, 1)
        path = b_t + alphas * (x_t - b_t)                           # (steps+1, T)

        with tf.GradientTape() as tape:
            tape.watch(path)
            scaled = (path - mean) / scale                          # same transform as _prepare_X
            probs = model(scaled[..., None], training=False)        # (steps+1, n_classes)
            target = probs[:, target_class]

        grads = tape.gradient(target, path)                         # (steps+1, T)
        avg_grads = tf.reduce_mean((grads[:-1] + grads[1:]) / 2.0, axis=0)   # trapezoidal rule
        ig = ((x_t - b_t) * avg_grads).numpy()

        if return_delta:
            delta = float(ig.sum() - (target[-1] - target[0]).numpy())
            return ig, delta
        return ig

    # ------------------------------------------------------------------
    # Model saving and loading
    # ------------------------------------------------------------------
    def save_model(self, model, save_dir="saved_models", prefix="model", extra_metadata=None):
        """
        Save model (.keras), scaler (.pkl) and metadata (.json), named <prefix>_<timestamp>.
        extra_metadata is merged into the metadata JSON.

        Returns dict with keys 'model_path', 'scaler_path', 'metadata_path'.
        """
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(save_dir, f"{prefix}_{timestamp}")
        paths = {
            "model_path": f"{base}.keras",
            "scaler_path": f"{base}_scaler.pkl",
            "metadata_path": f"{base}_metadata.json",
        }

        model.save(paths["model_path"])
        with open(paths["scaler_path"], "wb") as f:
            pickle.dump(self.scaler, f)

        metadata = {
            "training_date": timestamp,
            "n_classes": len(self.label_encoder) if self.label_encoder is not None else None,
            "classes": list(self.label_encoder) if self.label_encoder is not None else None,
            "label_decoder": self.label_decoder,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "regularization": self.regularization,
                "l2_lambda": self.l2_lambda,
                "dropout_rate": self.dropout_rate,
                "patience": self.patience,
                "random_state": self.random_state,
            },
            **(extra_metadata or {}),
        }
        with open(paths["metadata_path"], "w") as f:
            json.dump(metadata, f, indent=2)

        for path in paths.values():
            print(f"Saved {config.rel(path)}")
        return paths

    @classmethod
    def load_model(cls, model_path, scaler_path, metadata_path):
        """Load a model saved by save_model. Returns (keras model, CNN1D instance with scaler and labels)."""
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        hp = metadata["hyperparameters"]
        cnn = cls(
            random_state=hp["random_state"],
            learning_rate=hp["learning_rate"],
            regularization=hp["regularization"],
            l2_lambda=hp["l2_lambda"],
            dropout_rate=hp["dropout_rate"],
            patience=hp["patience"],
        )
        with open(scaler_path, "rb") as f:
            cnn.scaler = pickle.load(f)
        cnn.label_encoder = pd.Index(metadata["classes"])
        cnn.label_decoder = {int(k): v for k, v in metadata["label_decoder"].items()}

        model = tf.keras.models.load_model(model_path)
        print(f"Loaded {config.rel(model_path)} (classes: {metadata['classes']})")
        return model, cnn

    # ------------------------------------------------------------------
    # Train on full dataset and save
    # ------------------------------------------------------------------
    def fit_and_save(
        self,
        X, y,
        epochs=50,
        batch_size=16,
        save_dir="saved_models",
        model_name="model",
        device="unknown",
        preprocessing_info=None,
    ):
        """
        Train on the full dataset (no validation split) and save model, scaler and metadata.
        `device` and `preprocessing_info` are stored in the metadata; the app reads the
        preprocessing parameters from there. Returns the saved file paths.
        """
        X = self._as_array(X)
        labels, counts = np.unique(y, return_counts=True)
        print(f"Training {model_name} on {len(X)} samples: "
              + ", ".join(f"{l} {c}" for l, c in zip(labels, counts)))

        _, _, model, _ = self.fit_train_val(X, y, val_split=False, epochs=epochs, batch_size=batch_size)

        extra = {
            "device": device,
            "n_samples": len(X),
            "class_counts": {l: int(c) for l, c in zip(labels, counts)},
            "training_params": {"epochs": epochs, "batch_size": batch_size},
        }
        if preprocessing_info:
            extra["preprocessing"] = preprocessing_info
        return self.save_model(model, save_dir=save_dir, prefix=model_name, extra_metadata=extra)
