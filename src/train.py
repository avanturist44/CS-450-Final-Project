import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data import ECGDataset, load_cache
from src.metrics import pick_thresholds
from src.models import ECGClassifier, predict
from src.utils import get_device, load_config, set_seed


def train(cfg, model_name, seed, device):
    if model_name == "aligned":
        raise NotImplementedError

    t = cfg["train"]
    cache = load_cache(cfg["data"]["cache_dir"])
    mean, std, split = cache["mean"], cache["std"], cache["split"]
    train_x = np.asarray(cache["signals"][split["train"]])
    train_y = cache["labels"][split["train"]]
    val_x = np.asarray(cache["signals"][split["val"]])
    val_y = cache["labels"][split["val"]]

    loader = DataLoader(
        ECGDataset(train_x, train_y, mean, std),
        batch_size=t["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=t["num_workers"],
    )

    m = cfg["model"]
    model = ECGClassifier(len(cfg["data"]["classes"]), m["embed_dim"], m["proj_dim"], dropout=m["dropout"])
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * len(loader))
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(cfg["output_dir"])
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    run = f"{model_name}_seed{seed}"

    best_auroc, best_epoch, best_state, history = 0.0, 0, None, []
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        total = 0.0
        for batch in loader:
            x, y = batch["ecg"].to(device), batch["label"].to(device)
            loss = bce(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()

        train_loss = total / len(loader)
        val_auroc = roc_auc_score(val_y, predict(model, val_x, mean, std, device), average="macro")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auroc": val_auroc})
        print(f"epoch {epoch:2d}  train loss {train_loss:.4f}  val AUROC {val_auroc:.4f}")

        if val_auroc > best_auroc:
            best_auroc, best_epoch = val_auroc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # thresholds come from validation only, the test fold is never touched here
    model.load_state_dict(best_state)
    thresholds = pick_thresholds(val_y, predict(model, val_x, mean, std, device))

    torch.save(
        {
            "model": best_state,
            "thresholds": thresholds,
            "text_dim": None,
            "seed": seed,
            "epoch": best_epoch,
            "val_auroc": float(best_auroc),
        },
        out_dir / "checkpoints" / f"{run}.pt",
    )
    with open(out_dir / "logs" / f"{run}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"best epoch {best_epoch}, val AUROC {best_auroc:.4f}, saved {run}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--model", choices=["baseline", "aligned"], required=True)
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    cfg = load_config(args.config)
    seed = cfg["seed"] if args.seed is None else args.seed
    set_seed(seed)
    train(cfg, args.model, seed, get_device())


if __name__ == "__main__":
    main()
