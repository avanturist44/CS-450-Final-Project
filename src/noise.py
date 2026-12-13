from pathlib import Path

import numpy as np
import wfdb
from scipy.signal import butter, resample_poly, sosfiltfilt


def load_noise(root, types, target_fs, ma_highpass_hz=None):
    noise = {}
    for name in types:
        sig, info = wfdb.rdsamp(str(Path(root) / name))
        sig = resample_poly(sig, target_fs, info["fs"], axis=0)
        # the muscle record is mostly slow drift, which would just repeat the bw condition
        if name == "ma" and ma_highpass_hz:
            sos = butter(4, ma_highpass_hz, btype="highpass", fs=target_fs, output="sos")
            sig = sosfiltfilt(sos, sig, axis=0)
        noise[name] = sig.T.astype(np.float32)
    return noise


def add_noise(signals, sources, snr_db, rng):
    n, leads, length = signals.shape
    total = np.zeros(signals.shape, dtype=np.float32)
    for noise in sources:
        channel = rng.integers(noise.shape[0], size=(n, leads, 1))
        start = rng.integers(noise.shape[1] - length, size=(n, leads, 1))
        crop = noise[channel, start + np.arange(length)]
        crop = crop - crop.mean(axis=2, keepdims=True)
        # equal power per source, so "all" isn't just whichever record is loudest
        total += crop / np.maximum(crop.std(axis=2, keepdims=True), 1e-6)

    signal_power = signals.var(axis=2, keepdims=True)
    noise_power = np.maximum(total.var(axis=2, keepdims=True), 1e-12)
    scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
    return (signals + scale * total).astype(np.float32)


def noise_conditions(signals, noise, snr_levels, seed):
    kinds = {name: [sig] for name, sig in noise.items()}
    if len(noise) > 1:
        kinds["all"] = list(noise.values())

    for kind, sources in kinds.items():
        for snr_db in snr_levels:
            # same seed at every level, so only the noise strength changes between them
            rng = np.random.default_rng(seed)
            yield kind, snr_db, add_noise(signals, sources, snr_db, rng)
