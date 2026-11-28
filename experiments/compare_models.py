"""
Benchmark the 1D CNN against the classical baselines (SVM, LDA, Random Forest).

Every model is run through exactly the protocol of notebooks/1DCNN_results.ipynb,
so the CNN row here reproduces the notebook's numbers and the baselines are
directly comparable to it:

  * same preprocessing (config.TMIN / config.TMAX, no artifact removal,
    normalization + DWT + SNR filtering at their defaults)
  * same excluded animals (config.EXCLUDE)
  * 1) PRIMA LE DA, 10-fold CV                       -> BA mean ± SD over folds
  * 2) train PRIMA LE DA, test the other conditions   -> BA mean ± SD over N_SEEDS seeds
       (one fit per seed on the pooled test set, scored per condition + "mixed")
  * 3) all data pooled, 10-fold CV                    -> BA mean ± SD over folds
  * 4) leave-one-condition-out / leave-one-animal-out on all data, and
       leave-one-animal-out within PRIMA LE DA        -> BA mean ± SD over held-out groups
  * every setting also gets a 95% bootstrap CI over traces (as in the notebook)

Outputs (outputs/results/model_comparison_results/):
  results.csv      one row per model; columns balanced_accuracy_<setting>[_sd|_ci_lo|_ci_hi], f1_<setting>
  predictions.csv  every prediction (model, setting, seed, file, y_true, y_pred) for further analysis
"""
import os
import re
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from core import config
from core.helpers import get_data
from core.preprocessing import preprocess_save_all
from classifiers.CNN_classifier import CNN1D
from classifiers.SVM_classifier import SVM
from classifiers.LDA_classifier import LDA
from classifiers.RandomForest_classifier import RandomForest


warnings.filterwarnings(
    "ignore",
    message="The structure of `inputs` doesn't match the expected structure"
)


# ==========================================================
# CONFIG (matches notebooks/1DCNN_results.ipynb)
# ==========================================================
TMIN = config.TMIN
TMAX = config.TMAX
DO_ARTIFACT_REMOVAL = False

TRAIN = "PRIMA_LE_DA"
TEST = ["PRIMA_RCS_DA", "MP20_LE_DA", "MP20_RCS_LA", "RB20_RCS_LA"]
LABELS = config.LABELS

N_SPLITS = 10
N_SEEDS = 10          # repetitions of train PRIMA LE DA -> test
CV_SEED = 42          # fold assignment + model seed for every CV setting
RUN_GROUPED_CV = True # LoCo / LoAo settings (4); the slowest part of the run

MODELS = ["CNN1D", "SVM", "LDA", "RandomForest"]

# Tune the classical baselines (SVM/LDA/RF) with nested CV so they are on an
# equal footing with the tuned 1DCNN. LDA additionally uses uniform priors
# regardless of this flag.
TUNE_BASELINES = True

CNN_FIT = dict(epochs=config.EPOCHS, batch_size=config.BATCHSIZE)

# Column keys in results.csv (read by notebooks/model_comparison.ipynb)
KEYS = {
    "PRIMA_LE_DA": "prima",          # 10-fold CV
    "PRIMA_RCS_DA": "prima_rcs",
    "MP20_LE_DA": "mp20",
    "MP20_RCS_LA": "mp20_la_rcs",
    "RB20_RCS_LA": "rb20_rcs_la",
    "Test Mixed": "mixed",
    "All data": "all",               # 10-fold CV
    "LoCo": "loco",
    "LoAo": "loao",
    "PRIMA LE DA LoAo": "prima_loao",
}

RESULTS_DIR = os.path.join(config.OUTPUTS_DIR, "results", "model_comparison_results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results.csv")
PREDICTIONS_CSV = os.path.join(RESULTS_DIR, "predictions.csv")
LOG_FILE = os.path.join(RESULTS_DIR, "run.log")

# Identifies the setup a results row was produced with; rows from another
# setup are not treated as "done" when resuming.
RUN_TAG = f"tmin={TMIN};tmax={TMAX};ar={DO_ARTIFACT_REMOVAL};exclude={','.join(config.EXCLUDE)};seeds={N_SEEDS}"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ==========================================================
# LOGGING
# ==========================================================
def log(msg):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


# ==========================================================
# HELPERS
# ==========================================================
def animal(f):   # LE_PRIMA100_1_0_5ms_0.44mWmm2.csv -> "LE_PRIMA100_1"
    return re.match(r"(.+?_\d+)_\d+(?:[._]\d+)?ms_", os.path.basename(f)).group(1)


def make_model(name, seed):
    if name == "CNN1D":
        return CNN1D(random_state=seed, regularization="l2", learning_rate=config.LR,
                     l2_lambda=config.L2_LAMBDA, dropout_rate=config.DROPOUT)
    cls = {"SVM": SVM, "LDA": LDA, "RandomForest": RandomForest}[name]
    return cls(random_state=seed, tune=TUNE_BASELINES)


def fit_kwargs(name):
    return CNN_FIT if name == "CNN1D" else {}


def boot_ci(yt, yp, fs, B=2000):
    """95% CI of the balanced accuracy, bootstrapping over traces (all
    predictions of one trace -- e.g. from several seeds -- are drawn together).
    Same procedure as in 1DCNN_results.ipynb."""
    _, inv = np.unique(fs, return_inverse=True)
    U = inv.max() + 1
    W = np.random.default_rng(0).multinomial(U, np.full(U, 1 / U), B)[:, inv]
    recalls = [(W * ((yt == c) & (yp == c))).sum(1) / (W * (yt == c)).sum(1) for c in LABELS]
    ba = sum(recalls) / len(recalls)
    return np.nanpercentile(ba, 2.5), np.nanpercentile(ba, 97.5)


def kfold_cv(name, X, y, f):
    """10-fold CV. Returns pooled (y_true, y_pred, files) and the per-fold BA / F1."""
    out = make_model(name, CV_SEED).fit_cv(X, y, n_splits=N_SPLITS, **fit_kwargs(name))
    yt, yp = np.asarray(out[0]), np.asarray(out[1])

    # fit_cv pools predictions in fold order -> recover folds and matching files
    folds = [te for _, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=CV_SEED).split(X, y)]
    order = np.concatenate(folds)
    assert (y[order] == yt).all(), "fold order mismatch"
    bounds = np.cumsum([len(te) for te in folds])[:-1]
    ba = [balanced_accuracy_score(t, p) for t, p in zip(np.split(yt, bounds), np.split(yp, bounds))]
    f1 = [f1_score(t, p, average="weighted") for t, p in zip(np.split(yt, bounds), np.split(yp, bounds))]
    return (yt, yp, f[order]), ba, f1


def grouped_cv(name, X, y, f, groups):
    """Leave-one-group-out CV. Returns pooled predictions and the per-group BA / F1,
    plus the held-out group of every pooled prediction."""
    yts, yps, fss, gs, ba, f1 = [], [], [], [], [], []
    for g in sorted(set(groups)):
        te, tr = groups == g, groups != g
        t, p, _, _ = make_model(name, CV_SEED).fit_train_val(
            X[tr], y[tr], X_val=X[te], y_val=y[te], **fit_kwargs(name))
        t, p = np.asarray(t), np.asarray(p)
        yts.append(t); yps.append(p); fss.append(f[te]); gs.append(groups[te])
        ba.append(balanced_accuracy_score(t, p))
        f1.append(f1_score(t, p, average="weighted"))
    return (np.concatenate(yts), np.concatenate(yps), np.concatenate(fss)), ba, f1, np.concatenate(gs)


# ==========================================================
# MAIN
# ==========================================================
def compare_models():
    # Resume: skip models that already have a row for this exact setup
    if os.path.exists(RESULTS_CSV):
        df_results = pd.read_csv(RESULTS_CSV)
        done = set(df_results.loc[df_results["run_tag"] == RUN_TAG, "model"]) if "run_tag" in df_results else set()
        log(f"Resuming — already done for this setup: {sorted(done) or 'none'}")
    else:
        df_results, done = pd.DataFrame(), set()
        log("Starting new model comparison.")
    log(f"Setup: {RUN_TAG}")

    # -------------------------------
    # Preprocessing (once, shared by all models)
    # -------------------------------
    preprocess_save_all(tmin=TMIN, tmax=TMAX, do_artifact_removal=DO_ARTIFACT_REMOVAL, labels=LABELS)

    data = {}   # condition -> (X, y, files)
    for d in [TRAIN] + TEST:
        X, y, _, f = get_data(d, labels=LABELS)
        data[d] = np.asarray(X), np.asarray(y), np.asarray(f)
        log(f"{d}: {len(y)} traces")
    X_test, y_test, f_test = (np.concatenate([data[d][i] for d in TEST]) for i in range(3))
    test_dev = np.repeat(TEST, [len(data[d][1]) for d in TEST])
    X_all, y_all, f_all = (np.concatenate([data[d][i] for d in data]) for i in range(3))
    cond_all = np.repeat(list(data), [len(data[d][1]) for d in data])

    for model in MODELS:
        if model in done:
            log(f"Skipping {model} (already in results.csv for this setup)")
            continue
        log("=" * 60)
        log(f"Model {model}")
        t0 = time.time()

        try:
            scores = {}   # setting -> (per-repetition BA, per-repetition F1)
            preds = {}    # setting -> (y_true, y_pred, files, seed)

            # 1) PRIMA LE DA: 10-fold CV
            X, y, f = data[TRAIN]
            (yt, yp, fs), ba, f1 = kfold_cv(model, X, y, f)
            scores["PRIMA_LE_DA"] = ba, f1
            preds["PRIMA_LE_DA"] = yt, yp, fs, np.full(len(yt), CV_SEED)

            # 2) Train on PRIMA LE DA, test on the other conditions (repeated over seeds)
            for seed in range(N_SEEDS):
                yt, yp, _, _ = make_model(model, seed).fit_train_val(
                    X, y, X_val=X_test, y_val=y_test, **fit_kwargs(model))
                yt, yp = np.asarray(yt), np.asarray(yp)
                for name, m in [(d, test_dev == d) for d in TEST] + [("Test Mixed", np.ones(len(yt), bool))]:
                    b, f1s = scores.setdefault(name, ([], []))
                    b.append(balanced_accuracy_score(yt[m], yp[m]))
                    f1s.append(f1_score(yt[m], yp[m], average="weighted"))
                    t, p, fs, s = preds.get(name, ([], [], [], []))
                    preds[name] = np.r_[t, yt[m]], np.r_[p, yp[m]], np.r_[fs, f_test[m]], np.r_[s, np.full(m.sum(), seed)]
                log(f"  {model} train/test seed {seed}: mixed BA {scores['Test Mixed'][0][-1]:.3f}")

            # 3) All data combined: 10-fold CV
            (yt, yp, fs), ba, f1 = kfold_cv(model, X_all, y_all, f_all)
            scores["All data"] = ba, f1
            preds["All data"] = yt, yp, fs, np.full(len(yt), CV_SEED)

            # 4) LoCo / LoAo on all data, LoAo within PRIMA LE DA
            if RUN_GROUPED_CV:
                animals_all = np.array([animal(fi) for fi in f_all])
                for name, (Xg, yg, fg, groups) in {
                    "LoCo": (X_all, y_all, f_all, cond_all),
                    "LoAo": (X_all, y_all, f_all, animals_all),
                    "PRIMA LE DA LoAo": (X, y, f, np.array([animal(fi) for fi in f])),
                }.items():
                    (yt, yp, fs), ba, f1, _ = grouped_cv(model, Xg, yg, fg, groups)
                    scores[name] = ba, f1
                    preds[name] = yt, yp, fs, np.full(len(yt), CV_SEED)

            # -------------------------------
            # Save results
            # -------------------------------
            row = {"model": model, "run_tag": RUN_TAG}
            for name, (ba, f1) in scores.items():
                k = KEYS[name]
                yt, yp, fs, _ = preds[name]
                lo, hi = boot_ci(yt, yp, fs)
                row |= {
                    f"balanced_accuracy_{k}": np.mean(ba),
                    f"balanced_accuracy_{k}_sd": np.std(ba, ddof=1) if len(ba) > 1 else np.nan,
                    f"balanced_accuracy_{k}_ci_lo": lo,
                    f"balanced_accuracy_{k}_ci_hi": hi,
                    f"f1_{k}": np.mean(f1),
                    f"n_{k}": len(ba),   # folds / seeds / held-out groups
                }

            df_results = pd.concat([df_results, pd.DataFrame([row])], ignore_index=True)
            df_results.to_csv(RESULTS_CSV, index=False)

            df_preds = pd.concat([
                pd.DataFrame({"model": model, "setting": name, "seed": s.astype(int),
                              "file": [os.path.basename(x) for x in fs], "y_true": yt, "y_pred": yp})
                for name, (yt, yp, fs, s) in preds.items()
            ])
            df_preds.to_csv(PREDICTIONS_CSV, mode="a", header=not os.path.exists(PREDICTIONS_CSV), index=False)

            log(f"Model: {model} ({(time.time() - t0) / 60:.1f} min) | " + " | ".join(
                f"{name}: {row[f'balanced_accuracy_{KEYS[name]}']:.3f} ± {row[f'balanced_accuracy_{KEYS[name]}_sd']:.3f}"
                for name in scores))
            log(f"Results saved to {config.rel(RESULTS_CSV)}")

        except Exception as e:
            log("ERROR during model comparison:")
            log(str(e))
            log(traceback.format_exc())
            continue

    log("Model comparison finished.")


# ==========================================================
# ENTRY POINT
# ==========================================================
if __name__ == "__main__":
    compare_models()
