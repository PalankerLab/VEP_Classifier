import os

# Paths, anchored to the repo root so scripts work from any working directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")


def rel(path):
    """`path` relative to the repo root, for printing (unchanged if it lies outside the repo)."""
    path = os.path.abspath(path)
    return os.path.relpath(path, PROJECT_ROOT) if path.startswith(PROJECT_ROOT + os.sep) else path

# CNN training
BATCHSIZE = 8
EPOCHS = 30
LR = 0.005
DROPOUT = 0.2
L2_LAMBDA = 0.0001

# Preprocessing
TMIN = 0
TMAX = 500
SNR_THRESHOLD = 1.0

RANDOM_STATE = 42

DEVICES = ["PRIMA_LE_DA", "MP20_LE_DA", "PRIMA_RCS_DA", "MP20_RCS_LA", "RB20_RCS_LA"]
LABELS = ["BC_Only", "BC_and_RGC"]

# Animals to leave out of every dataset, by filename prefix (e.g. "RCS_MP20_9" -> RCS_MP20_9_3ms_...csv)
EXCLUDE = []
