import argparse

from src.utils import get_device, load_config


def evaluate(cfg, models, seeds, device):
    raise NotImplementedError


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
