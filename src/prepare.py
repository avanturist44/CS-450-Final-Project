import argparse
from pathlib import Path

import numpy as np

from src.data import build_labels, fit_normalizer, load_metadata, load_signals, split_indices
from src.text import embed_reports, index_reports
from src.utils import get_device, load_config


def prepare(cfg, device, force=False):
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

    np.save(cache / "labels.npy", labels)
    np.savez(cache / "split.npz", **split)
    meta.to_csv(cache / "meta.csv")

    if force or not (cache / "signals.npy").exists():
        signals = load_signals(meta, d["root"], d["sampling_rate"])
        bad = int((~np.isfinite(signals)).sum())
        flat = int((signals.max(axis=2) == signals.min(axis=2)).sum())
        print(f"signals {signals.shape}, {bad} non-finite values, {flat} flat leads")

        mean, std = fit_normalizer(signals[split["train"]])
        np.save(cache / "signals.npy", signals)
        np.savez(cache / "norm.npz", mean=mean, std=std)
    else:
        print("signals already cached, pass --force to rebuild")

    if force or not (cache / "text_emb.npy").exists():
        unique, report_ids = index_reports(meta["report"])
        has_report = report_ids >= 0
        shared = int((np.bincount(report_ids[has_report])[report_ids[has_report]] > 1).sum())
        print(f"{len(unique)} distinct reports, {int((~has_report).sum())} ECGs without one, "
              f"{shared} ECGs share their report text with another ECG")

        unique_emb = embed_reports(unique, cfg["text"]["encoder"], cfg["text"]["batch_size"], device)
        text_emb = np.zeros((len(meta), unique_emb.shape[1]), dtype=np.float32)
        text_emb[has_report] = unique_emb[report_ids[has_report]]
        np.save(cache / "text_emb.npy", text_emb)
        np.save(cache / "report_ids.npy", report_ids)
        print(f"text embeddings {text_emb.shape}")
    else:
        print("text embeddings already cached, pass --force to rebuild")

    print(f"saved to {cache}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    prepare(load_config(args.config), get_device(), args.force)


if __name__ == "__main__":
    main()
