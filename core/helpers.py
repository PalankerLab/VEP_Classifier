import os
import pandas as pd
from core import config


BASE_DIR = os.path.join(config.DATA_DIR, "Preprocessed_VEP_Data")


def load_signal(file):
    """Raw recording -> time (ms), Chan 3."""
    df = pd.read_csv(file, skiprows=1)[['Step 1', 'Chan 3']]
    df = df.drop(index=0).reset_index(drop=True).apply(pd.to_numeric)   # drop the sub-header row
    return df['Step 1'].values, df['Chan 3'].values


def load_preprocessed_signal(file):
    df = pd.read_csv(file)
    return df['Time'].values, df['Signal'].values


def load_dataset_paths(base_dir=BASE_DIR, devices=config.DEVICES, labels=config.LABELS, ext=".csv"):
    """
    Nested dict of file paths per device and label, e.g. paths["PRIMA_LE_DA"]["BC_Only"].
    Animals in config.EXCLUDE are left out; missing directories give an empty list.
    """
    excluded = tuple(a + "_" for a in config.EXCLUDE)
    paths = {}
    for device in devices:
        paths[device] = {}
        for label in labels:
            dir_path = os.path.join(base_dir, device, label)
            if not os.path.isdir(dir_path):
                print(f"Warning: Directory not found, skipping: {config.rel(dir_path)}")
                paths[device][label] = []
                continue
            paths[device][label] = [
                os.path.join(dir_path, f)
                for f in os.listdir(dir_path)
                if f.endswith(ext) and not f.startswith(excluded)
            ]
            if not paths[device][label]:
                print(f"Warning: No {ext} files found in {config.rel(dir_path)}")
    return paths


def get_data(device="PRIMA_LE_DA", labels=config.LABELS):
    """Preprocessed traces of one condition.

    Returns (X, y, [], files). The third element is always empty; it is kept
    so that existing callers can still unpack four values.
    """
    paths = load_dataset_paths(base_dir=BASE_DIR, devices=[device], labels=labels)
    X, y, files = [], [], []
    for label in labels:
        for file in paths[device][label]:
            X.append(load_preprocessed_signal(file)[1])
            y.append(label)
            files.append(file)
    return X, y, [], files
