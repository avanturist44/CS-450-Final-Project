import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import load_cache
from src.metrics import compute_metrics
from src.models import ECGClassifier, predict
from src.noise import load_noise, noise_conditions
from src.utils import get_device, load_config


def load_model(cfg, path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    m = cfg["model"]
    model = ECGClassifier(
        len(cfg["data"]["classes"]), m["embed_dim"], m["proj_dim"], ckpt["text_dim"], m["dropout"]
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["thresholds"]


def evaluate(cfg, models, seeds, device):
    out_dir = Path(cfg["output_dir"])
    classes = cfg["data"]["classes"]
    cache = load_cache(cfg["data"]["cache_dir"])
    mean, std = cache["mean"], cache["std"]
    test_x = np.asarray(cache["signals"][cache["split"]["test"]])
    test_y = cache["labels"][cache["split"]["test"]]

    runs = {}
    for name in models:
        for seed in seeds:
            path = out_dir / "checkpoints" / f"{name}_seed{seed}.pt"
            if path.exists():
                runs[(name, seed)] = load_model(cfg, path, device)
            else:
                print(f"no checkpoint for {name} seed {seed}, skipping")
    if not runs:
        raise SystemExit("nothing to evaluate, train a model first")

    rows = []

    def score(noise, snr_db, signals):
        for (name, seed), (model, thresholds) in runs.items():
            probs = predict(model, signals, mean, std, device)
            metrics = compute_metrics(test_y, probs, thresholds, classes)
            rows.append({"model": name, "seed": seed, "noise": noise, "snr_db": snr_db, **metrics})

    score("clean", np.nan, test_x)
    n = cfg["noise"]
    noise = load_noise(n["root"], n["types"], cfg["data"]["sampling_rate"], n["ma_highpass_hz"])
    for kind, snr_db, noisy in noise_conditions(test_x, noise, n["snr_db"], n["seed"]):
        score(kind, snr_db, noisy)

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "results.csv", index=False)

    summary = results.groupby(["noise", "snr_db", "model"], sort=False, dropna=False)
    summary = summary[["macro_f1", "macro_auroc"]].mean().unstack("model")
    print(summary.round(3).to_string())
    print(f"saved {out_dir / 'results.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--models", nargs="+", default=["baseline", "aligned"])
    p.add_argument("--seeds", nargs="+", type=int)
    args = p.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or cfg["eval"]["seeds"]
    evaluate(cfg, args.models, seeds, get_device())


if __name__ == "__main__":
    main()
