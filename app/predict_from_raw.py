"""Prediction pipeline for raw VEP files: preprocessing + classification."""
import json
import numpy as np
from core import config
from core.preprocessing import preprocess_signal
from classifiers.CNN_classifier import CNN1D


class VEPPredictor:
    def __init__(self, model_path, scaler_path, metadata_path):
        self.model, self.cnn = CNN1D.load_model(model_path, scaler_path, metadata_path)
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

    def preprocess_raw_file(self, filepath):
        """Preprocess one raw file with the parameters stored in the model's metadata.
        Returns (time, signal, snr)."""
        p = self.metadata.get('preprocessing', {})
        return preprocess_signal(
            filepath,
            normalize=p.get('normalize', True),
            do_artifact_removal=p.get('artifact_removal', False),
            do_dwt_downsampling=p.get('dwt_downsampling', True),
            tmin=p.get('tmin', config.TMIN),
            tmax=p.get('tmax', config.TMAX),
            dwt_level=p.get('dwt_level', 4),
        )

    def predict(self, filepath):
        """
        Preprocess a raw file and classify it.

        Returns dict with keys 'class', 'probabilities' (per class), 'time',
        'signal' (preprocessed), 'snr' and 'confidence' (max probability).
        """
        time, signal, snr = self.preprocess_raw_file(filepath)
        X = self.cnn._prepare_X(np.asarray(signal).reshape(1, -1), fit=False)
        probs = self.model.predict(X, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        return {
            'class': self.cnn.label_decoder[pred_idx],
            'probabilities': {self.cnn.label_decoder[i]: float(p) for i, p in enumerate(probs)},
            'time': time,
            'signal': signal,
            'snr': float(snr),
            'confidence': float(probs[pred_idx]),
        }
