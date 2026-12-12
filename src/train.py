import argparse

from src.utils import get_device, load_config, set_seed


def train(cfg, model_name, seed, device):
    raise NotImplementedError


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
