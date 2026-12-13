import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from torch.utils.data import Dataset
from tqdm import tqdm


def load_metadata(root):
    meta = pd.read_csv(Path(root) / "ptbxl_database.csv", index_col="ecg_id")
    meta["scp_codes"] = meta["scp_codes"].apply(ast.literal_eval)
    return meta


def build_labels(meta, root, classes):
    statements = pd.read_csv(Path(root) / "scp_statements.csv", index_col=0)
    code_to_class = statements.loc[statements["diagnostic"] == 1, "diagnostic_class"].to_dict()

    # likelihood 0 means "not graded", not "absent", so every listed code counts
    labels = np.zeros((len(meta), len(classes)), dtype=np.float32)
    for i, codes in enumerate(meta["scp_codes"]):
        for code in codes:
            if code in code_to_class:
                labels[i, classes.index(code_to_class[code])] = 1.0

    keep = labels.sum(axis=1) > 0
    return meta[keep], labels[keep]


def load_signals(meta, root, sampling_rate):
    column = "filename_lr" if sampling_rate == 100 else "filename_hr"
    signals = np.empty((len(meta), 12, sampling_rate * 10), dtype=np.float32)
    for i, name in enumerate(tqdm(meta[column], desc="loading ECGs")):
        sig, _ = wfdb.rdsamp(str(Path(root) / name))
        signals[i] = sig.T
    return signals


def split_indices(meta, train_folds, val_fold, test_fold):
    fold = meta["strat_fold"].to_numpy()
    split = {
        "train": np.flatnonzero(np.isin(fold, train_folds)),
        "val": np.flatnonzero(fold == val_fold),
        "test": np.flatnonzero(fold == test_fold),
    }

    patients = {name: set(meta["patient_id"].iloc[idx]) for name, idx in split.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if patients[a] & patients[b]:
            raise ValueError(f"patients shared between {a} and {b}")
    return split


def fit_normalizer(train_signals):
    leads = range(train_signals.shape[1])
    mean = np.array([train_signals[:, i].mean(dtype=np.float64) for i in leads])
    std = np.array([train_signals[:, i].std(dtype=np.float64) for i in leads])
    return mean.astype(np.float32)[:, None], std.astype(np.float32)[:, None]


def load_cache(cache_dir):
    cache_dir = Path(cache_dir)
    norm = np.load(cache_dir / "norm.npz")
    cache = {
        "signals": np.load(cache_dir / "signals.npy", mmap_mode="r"),
        "labels": np.load(cache_dir / "labels.npy"),
        "split": dict(np.load(cache_dir / "split.npz")),
        "mean": norm["mean"],
        "std": norm["std"],
        "meta": pd.read_csv(cache_dir / "meta.csv", index_col="ecg_id"),
    }
    if (cache_dir / "text_emb.npy").exists():
        cache["text_emb"] = np.load(cache_dir / "text_emb.npy")
        cache["report_ids"] = np.load(cache_dir / "report_ids.npy")
    return cache


class ECGDataset(Dataset):
    # signals stay in mV so noise can be added before normalizing
    def __init__(self, signals, labels, mean, std, text_emb=None, report_ids=None):
        self.signals = signals
        self.labels = labels
        self.mean = mean
        self.std = std
        self.text_emb = text_emb
        self.report_ids = report_ids

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = (np.asarray(self.signals[idx]) - self.mean) / self.std
        item = {"ecg": torch.from_numpy(x), "label": torch.from_numpy(self.labels[idx])}
        if self.text_emb is not None:
            item["text"] = torch.from_numpy(self.text_emb[idx])
            item["report_id"] = int(self.report_ids[idx])
        return item
