import os
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")

import pandas as pd
from itertools import product
import numpy as np
import time
import traceback
import warnings
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

from core.helpers import load_dataset_paths
from classifiers.CNN_classifier import CNN1D
from core.preprocessing import (
    BASE_DIR as RAW_DIR,
    load_signal_both_channels,
    extract_PulseWidth_SignalPower,
    preprocess_raw,
)
from core import config

warnings.filterwarnings(
    "ignore",
    message="The structure of `inputs` doesn't match the expected structure"
)


# ==========================================================
# CONFIG
# ==========================================================
N_SPLITS = 10
N_JOBS = 7  # configs trained in parallel (one process each); leaves one core free
N_RANDOM_CONFIGS = 100  # run this many randomly drawn configs from the grid; None = full grid
RANDOM_SEED = 42  # fixed, so a restarted run draws the same configs (resume keeps working)
LABELS = config.LABELS

RESULTS_DIR = os.path.join(config.OUTPUTS_DIR, "results", "hyperparam_results")
RESULTS_CSV = os.path.join(RESULTS_DIR, "results_preprocessing.csv")
LOG_FILE = os.path.join(RESULTS_DIR, "run.log")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Order matters: it fixes the fold assignment of the combined CV
ALL_DEVICES = ["PRIMA_LE_DA", "PRIMA_RCS_DA", "MP20_LE_DA", "MP20_RCS_LA", "RB20_RCS_LA"]
TRAIN_DEVICE = "PRIMA_LE_DA"
TEST_DEVICES = ["MP20_LE_DA", "PRIMA_RCS_DA", "MP20_RCS_LA", "RB20_RCS_LA"]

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
# HYPERPARAM GRID
# ==========================================================
HYPERPARAM_GRID = {
    # preprocessing
    "TMAX": list(range(20, 501, 20)),   # 20, 40, ..., 500 ms
    "NORMALIZE": [True],
    "SNR_FILTERING": [True],
    "ARTIFACT_REMOVAL": [False],
    "DWT_DOWNSAMPLING": [True],
    "SNR_THRESHOLD": [1.0],
    # learning (fixed to config; the learning-parameter search used
    # learning_rate [5e-4, 1e-3, 5e-3], epochs [20, 30, 50], batch_size [8, 16, 32],
    # dropout_rate [0.2, 0.3, 0.4], l2_lambda [1e-4, 1e-3, 5e-3])
    "regularization": ["l2"],
    "learning_rate": [config.LR],
    "epochs": [config.EPOCHS],
    "batch_size": [config.BATCHSIZE],
    "dropout_rate": [config.DROPOUT],
    "l2_lambda": [config.L2_LAMBDA],
}


def generate_configs(grid):
    keys = list(grid.keys())
    for values in product(*grid.values()):
        cfg = dict(zip(keys, values))
        # SNR_THRESHOLD has no effect without SNR filtering: run that case
        # only once (with the first threshold) instead of once per threshold.
        if not cfg["SNR_FILTERING"] and cfg["SNR_THRESHOLD"] != grid["SNR_THRESHOLD"][0]:
            continue
        yield cfg


def config_key(cfg):
    """Identifies a config, whether it is a dict or a row read back from the CSV."""
    return tuple(str(cfg.get(k)) for k in HYPERPARAM_GRID)


# ==========================================================
# DATA (in memory, nothing written to disk)
# ==========================================================
def load_raw_data():
    """Read every raw trial once. Parsing the CSVs is the slow part of
    preprocessing and does not depend on any hyperparameter."""
    paths = load_dataset_paths(base_dir=RAW_DIR, devices=ALL_DEVICES, labels=LABELS)
    raw = []
    for device in ALL_DEVICES:
        for label in LABELS:
            for file in paths[device][label]:
                time_, ch1, ch3 = load_signal_both_channels(file)
                stim_dur, _ = extract_PulseWidth_SignalPower(file)
                raw.append(dict(device=device, label=label,
                                time=time_, ch1=ch1, ch3=ch3, stim_dur=stim_dur))
    return raw


def preprocess_in_memory(raw, cfg):
    """Same steps and SNR filter as preprocess_save_all, returned as arrays."""
    X, y, devices = [], [], []
    for r in raw:
        _, signal, snr = preprocess_raw(
            r["time"], r["ch1"], r["ch3"], r["stim_dur"],
            normalize=cfg["NORMALIZE"],
            do_artifact_removal=cfg["ARTIFACT_REMOVAL"],
            do_dwt_downsampling=cfg["DWT_DOWNSAMPLING"],
            tmax=cfg["TMAX"],
        )
        # `not (snr >= t)` so that a NaN SNR is excluded too
        if cfg["SNR_FILTERING"] and not (snr >= cfg["SNR_THRESHOLD"]):
            continue
        X.append(signal)
        y.append(r["label"])
        devices.append(r["device"])
    return np.array(X), np.array(y), np.array(devices)


# ==========================================================
# ONE CONFIG (runs in a worker process)
# ==========================================================
def run_config(cfg, X, y, devices):
    """Train and evaluate one config. Returns (cfg, result_row, error)."""
    try:
        def new_cnn():
            return CNN1D(
                regularization=cfg["regularization"],
                learning_rate=cfg["learning_rate"],
                dropout_rate=cfg["dropout_rate"],
                l2_lambda=cfg["l2_lambda"],
            )

        row = {**cfg, "n_samples": len(X)}

        # 0) COMBINED DATASET (all devices) -> 10-fold CV
        cnn = new_cnn()
        y_true, y_pred, cv = cnn.fit_cv(
            X, y, epochs=cfg["epochs"], batch_size=cfg["batch_size"], n_splits=N_SPLITS,
        )
        row["balanced_accuracy_combined"] = balanced_accuracy_score(y_true, y_pred)
        row["balanced_accuracy_combined_mean"] = cv["balanced_accuracy"]["mean"]
        row["balanced_accuracy_combined_sd"] = cv["balanced_accuracy"]["sd"]

        # 1) TRAIN_DEVICE -> 10-fold CV
        is_train = devices == TRAIN_DEVICE
        X_train, y_train = X[is_train], y[is_train]

        cnn = new_cnn()
        y_true, y_pred, cv = cnn.fit_cv(
            X_train, y_train, epochs=cfg["epochs"], batch_size=cfg["batch_size"], n_splits=N_SPLITS,
        )
        name = TRAIN_DEVICE.lower()
        row[f"balanced_accuracy_{name}"] = balanced_accuracy_score(y_true, y_pred)
        row[f"balanced_accuracy_{name}_mean"] = cv["balanced_accuracy"]["mean"]
        row[f"balanced_accuracy_{name}_sd"] = cv["balanced_accuracy"]["sd"]

        # 2-5) Train once on all of TRAIN_DEVICE, test on each other device.
        # One model is enough: the test device is never used during training,
        # so training a separate model per test device gives the same model.
        cnn = new_cnn()
        _, _, model, _ = cnn.fit_train_val(
            X_train, y_train, epochs=cfg["epochs"], batch_size=cfg["batch_size"], val_split=False,
        )
        for device in TEST_DEVICES:
            is_test = devices == device
            y_pred = cnn.predict(model, X[is_test], verbose=False)
            row[f"balanced_accuracy_{device.lower()}"] = balanced_accuracy_score(y[is_test], y_pred)

        return cfg, row, None

    except Exception:
        return cfg, None, traceback.format_exc()


# ==========================================================
# MAIN SEARCH LOOP
# ==========================================================
def hyperparam_search_cv():
    # Resume: skip configs that are already in the results CSV
    if os.path.exists(RESULTS_CSV):
        df_results = pd.read_csv(RESULTS_CSV)
        done = {config_key(row) for _, row in df_results.iterrows()}
    else:
        df_results = pd.DataFrame()
        done = set()

    configs = list(generate_configs(HYPERPARAM_GRID))
    if N_RANDOM_CONFIGS is not None and N_RANDOM_CONFIGS < len(configs):
        log(f"Random search: {N_RANDOM_CONFIGS} of {len(configs)} grid configs (seed {RANDOM_SEED}).")
        rng = np.random.default_rng(RANDOM_SEED)
        picked = sorted(rng.choice(len(configs), N_RANDOM_CONFIGS, replace=False))
        configs = [configs[i] for i in picked]

    todo = [cfg for cfg in configs if config_key(cfg) not in done]
    log(f"{len(done)} configs already done, {len(todo)} to run on {N_JOBS} workers.")
    if not todo:
        return

    log("Loading raw data...")
    raw = load_raw_data()
    log(f"Loaded {len(raw)} trials.")

    # Preprocessing is cheap once the raw data is loaded, so it runs here and
    # each worker only receives the finished arrays for its config.
    def tasks():
        for cfg in todo:
            X, y, devices = preprocess_in_memory(raw, cfg)
            yield delayed(run_config)(cfg, X, y, devices)

    # Results arrive in order of completion; each one is saved right away.
    results = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(tasks())

    for i, (cfg, row, error) in enumerate(results, start=1):
        log("=" * 60)
        log(f"Config {i}/{len(todo)}: " + ", ".join(f"{k}={v}" for k, v in cfg.items()))

        if error:
            log("ERROR during config execution")
            log(error)
            continue

        df_results = pd.concat([df_results, pd.DataFrame([row])], ignore_index=True)
        df_results.to_csv(RESULTS_CSV, index=False)

        log(
            f"n={row['n_samples']} | "
            f"COMBINED(CV) BalAcc: {row['balanced_accuracy_combined']:.4f} "
            f"(μ={row['balanced_accuracy_combined_mean']:.4f} ± {row['balanced_accuracy_combined_sd']:.4f}) | "
            f"{TRAIN_DEVICE}(CV) BalAcc: {row[f'balanced_accuracy_{TRAIN_DEVICE.lower()}']:.4f}"
        )
        log("Test BalAcc: " + " | ".join(
            f"{d}: {row[f'balanced_accuracy_{d.lower()}']:.4f}" for d in TEST_DEVICES
        ))

    log(f"Hyperparameter search finished. Results in {config.rel(RESULTS_CSV)}")


# ==========================================================
# ENTRY POINT
# ==========================================================
if __name__ == "__main__":
    hyperparam_search_cv()
