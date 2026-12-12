import argparse
from pathlib import Path

import numpy as np

from src.data import build_labels, fit_normalizer, load_metadata, load_signals, split_indices
from src.utils import get_device, load_config


def prepare(cfg, device):
    d = cfg["data"]
    cache = Path(d["cache_dir"])
    cache.mkdir(parents=True, exist_ok=True)

    meta_all = load_metadata(d["root"])
    meta, labels = build_labels(meta_all, d["root"], d["classes"])
    split = split_indices(meta, d["train_folds"], d["val_fold"], d["test_fold"])

    print(f"{len(meta_all)} records, {len(meta)} with a diagnostic label")
    for name, idx in split.items():
        counts = labels[idx].sum(axis=0).astype(int)
        per_class = ", ".join(f"{c} {n}" for c, n in zip(d["classes"], counts))
        patients = meta["patient_id"].iloc[idx].nunique()
        print(f"{name}: {len(idx)} ECGs, {patients} patients | {per_class}")

    signals = load_signals(meta, d["root"], d["sampling_rate"])
    bad = int((~np.isfinite(signals)).sum())
    flat = int((signals.max(axis=2) == signals.min(axis=2)).sum())
    print(f"signals {signals.shape}, {bad} non-finite values, {flat} flat leads")

    mean, std = fit_normalizer(signals[split["train"]])

    np.save(cache / "signals.npy", signals)
    np.save(cache / "labels.npy", labels)
    np.savez(cache / "split.npz", **split)
    np.savez(cache / "norm.npz", mean=mean, std=std)
    meta.to_csv(cache / "meta.csv")
    print(f"saved to {cache}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    prepare(load_config(args.config), get_device())


if __name__ == "__main__":
    main()
