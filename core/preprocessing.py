from core.helpers import load_dataset_paths
from core import config
from collections import defaultdict
import pandas as pd
import numpy as np
import os
import shutil
import pywt


BASE_DIR = os.path.join(config.DATA_DIR, "Labelled_VEP_Data")
OUTPUT_DIR = os.path.join(config.DATA_DIR, "Preprocessed_VEP_Data")


def dwt_downsampling(signal, wavelet='db4', level=1):
    """Approximation coefficients of a `level`-level DWT."""
    return np.asarray(pywt.wavedec(signal, wavelet, level=level)[0])


def preprocess_signal(file, normalize=True, do_artifact_removal=False, do_dwt_downsampling=True,
                      tmin=config.TMIN, tmax=config.TMAX, dwt_level=4):
    """Load one raw trial and preprocess it. Returns (time, signal, snr)."""
    time, ch1, ch3 = load_signal_both_channels(file)
    stim_dur, _ = extract_PulseWidth_SignalPower(file)
    return preprocess_raw(time, ch1, ch3, stim_dur,
                          normalize=normalize,
                          do_artifact_removal=do_artifact_removal,
                          do_dwt_downsampling=do_dwt_downsampling,
                          tmin=tmin, tmax=tmax, dwt_level=dwt_level)


def preprocess_raw(time, ch1, ch3, stim_dur, normalize=True, do_artifact_removal=False, do_dwt_downsampling=True,
                   tmin=config.TMIN, tmax=config.TMAX, dwt_level=4):
    """Preprocess one trial from already-loaded raw channels (see preprocess_signal)."""
    # Average the two stimulation phases first, so artifact removal sees a single artifact window
    ch3_avg, time_avg = average_two_phases(ch3, time)
    ch1_avg, _ = average_two_phases(ch1, time)

    if do_artifact_removal:
        ch1_avg = baseline_correction(ch1_avg)
        ch3_avg = baseline_correction(ch3_avg)
        ch3_avg = artifact_removal(ch1_avg, ch3_avg, time_avg, stim_dur=stim_dur)

    snr = compute_vep_snr(time_avg, ch3_avg)
    time_out, signal = trim(ch3_avg, time_avg, t_min=tmin, t_max=tmax)
    if do_dwt_downsampling:
        signal = dwt_downsampling(signal, wavelet="db4", level=dwt_level)
        time_out = np.linspace(time_out[0], time_out[-1], len(signal))
    if normalize:
        signal = normalize_signal(signal)
    return time_out, signal, snr


def load_signal_both_channels(file):
    """Raw recording -> time (ms), Chan 1, Chan 3."""
    df = pd.read_csv(file, skiprows=1)[['Step 1', 'Chan 1', 'Chan 3']]
    df = df.drop(index=0).reset_index(drop=True).apply(pd.to_numeric)   # drop the sub-header row
    return df['Step 1'].values, df['Chan 1'].values, df['Chan 3'].values


def average_two_phases(signal, time):
    N = len(signal) // 2
    return (signal[:N] + signal[N:2 * N]) / 2, time[:N]


def extract_PulseWidth_SignalPower(filename):
    """Pulse width (ms) and irradiance (mW/mm²) from a file name such as
    LE_PRIMA100_1_0_5ms_0.44mWmm2.csv -> (0.5, 0.44).
    Falls back to 10 ms and 0 mW/mm² when a value cannot be parsed."""
    parts = os.path.splitext(os.path.basename(filename))[0].split("_")

    try:
        i = next(i for i, p in enumerate(parts) if "ms" in p.lower())
        pulse = parts[i]
        if i > 0 and parts[i - 1] == '0':   # "0", "5ms" -> "0_5ms"
            pulse = f"0_{pulse}"
        pulse_width = float(pulse.replace("ms", "").replace("_", "."))
    except Exception:
        pulse_width = 10.0
        print(f"Could not parse pulse width for file: {config.rel(filename)}, using default 10 ms")

    try:
        irradiance = float(next(p for p in parts if "mWmm2" in p).replace("mWmm2", ""))
    except (StopIteration, ValueError):
        irradiance = 0

    return pulse_width, irradiance


def scale_artifact(ch1, ch3, time, stim_dur=10):
    dt = time[1] - time[0]
    i0 = int(np.where(time == 0)[0][0])
    max_range = i0 + 1 + int(round(stim_dur / dt))
    ind = int(np.argmax(np.abs(ch1[:max_range])))
    ch1_max = np.abs(ch1[ind])   # MATLAB's max(abs(...)) returns the absolute value
    ch3_max = ch3[ind]
    return (ch1_max - ch1[i0]) / (ch3_max - ch3[i0])


def baseline_correction(signal):
    return signal - signal[20]


def artifact_removal(ch1, ch3, time, stim_dur=10):
    """Device-artifact removal, transcribed from the MATLAB:

        maxRange = 1:(41+PulseDur*2);
        [ch1_max,Ind] = max(abs(ch1(maxRange)));
        ch3_max = ch3(Ind);
        scale = (ch1_max-ch1(41))/(ch3_max-ch3(41));
        ch3_noArti = ch3 - ch1./scale;
    """
    return ch3 - ch1 / scale_artifact(ch1, ch3, time, stim_dur=stim_dur)


def trim(signal, time, t_min=None, t_max=200):
    if t_min is None:
        t_min = time[0]
    mask = (time >= t_min) & (time <= t_max)
    return time[mask], signal[mask]


def normalize_signal(signal):
    return (signal - np.min(signal)) / (np.max(signal) - np.min(signal))


def compute_vep_snr(time, signal, signal_window=100, noise_center=450, noise_window=100):
    """Peak-to-peak amplitude in [0, signal_window] ms over that in a noise window around noise_center ms."""
    sig = signal[(time >= 0) & (time <= signal_window)]
    noise = signal[(time >= noise_center - noise_window / 2) & (time <= noise_center + noise_window / 2)]
    noise_p2p = np.ptp(noise)
    return np.ptp(sig) / noise_p2p if noise_p2p != 0 else np.inf


def preprocess_save_all(base_dir=BASE_DIR,
                        output_dir=OUTPUT_DIR,
                        devices=config.DEVICES,
                        labels=config.LABELS,
                        normalize=True,
                        do_artifact_removal=False,
                        do_dwt_downsampling=True,
                        tmin=config.TMIN,
                        tmax=config.TMAX,
                        SNR_filtering=True,
                        SNR_threshold=config.SNR_THRESHOLD):
    """Preprocess every raw trial and write it to output_dir/<device>/<label>/, replacing that device's folder."""
    excluded = defaultdict(lambda: defaultdict(int))

    for device, label_dict in load_dataset_paths(base_dir=base_dir, devices=devices, labels=labels).items():
        device_output_dir = os.path.join(output_dir, device)
        if os.path.exists(device_output_dir):
            shutil.rmtree(device_output_dir)
            print(f"Removed existing folder: {config.rel(device_output_dir)}")

        for label, file_list in label_dict.items():
            out_dir = os.path.join(output_dir, device, label)
            os.makedirs(out_dir, exist_ok=True)

            for file_path in file_list:
                time, signal, snr = preprocess_signal(
                    file_path,
                    tmin=tmin,
                    tmax=tmax,
                    normalize=normalize,
                    do_artifact_removal=do_artifact_removal,
                    do_dwt_downsampling=do_dwt_downsampling,
                )
                # `not (snr >= t)` rather than `snr < t`, so that a NaN SNR is excluded too
                if SNR_filtering and not (snr >= SNR_threshold):
                    excluded[device][label] += 1
                    continue

                out_path = os.path.join(out_dir, os.path.basename(file_path))
                pd.DataFrame({"Time": time, "Signal": signal}).to_csv(out_path, index=False)

    print(f"\nExcluded files due to low SNR (<{SNR_threshold})")
    print(f"Total excluded: {sum(sum(d.values()) for d in excluded.values())}")
    for device in devices:
        print(f"\n  {device}: {sum(excluded[device].values())}")
        for label, n in excluded[device].items():
            print(f"    {label}: {n}")
