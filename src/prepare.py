import argparse

from src.utils import get_device, load_config


def prepare(cfg, device):
    raise NotImplementedError


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args()
    prepare(load_config(args.config), get_device())


if __name__ == "__main__":
    main()
