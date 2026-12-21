"""Evaluate a GridGT checkpoint on held-out PowerGraph samples."""

import argparse
import json
from pathlib import Path

import torch

from data import DEFAULT_SEED, GRIDS, PowerGrid
from gridgt import GridGT
from train import SETTINGS, model_config, test_metrics


def load_model(path, grid, task):
    run = path.with_name("run.json")
    if run.is_file():
        meta = json.loads(run.read_text())
        if (grid, task) != (meta["grid"], meta["task"]):
            raise ValueError("Grid or task differs from run.json.")
        config, split = meta["config"], meta["data_seed"]
    else:
        if (task, grid) not in SETTINGS:
            raise ValueError("Provide run.json alongside the weights for this grid.")
        _, kcl_max, condition, hops = SETTINGS[task, grid]
        config, split = model_config(kcl_max, condition, hops), DEFAULT_SEED

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = GridGT(config)
    model.load_state_dict(checkpoint.get("net", checkpoint), strict=True)
    return model.eval(), split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", required=True, choices=GRIDS)
    parser.add_argument("--task", required=True, choices=["pf", "opf"])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing weights file: {args.weights}")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable. Omit --device to run on CPU.")
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    try:
        model, split = load_model(args.weights, args.grid, args.task)
    except ValueError as exc:
        parser.error(str(exc))
    task = "node" if args.task == "pf" else "nodeopf4"
    dataset = PowerGrid(args.dataset_root, args.grid, task, split)
    scores = test_metrics(model.to(device), dataset, device)
    print(json.dumps(dict(grid=args.grid, task=args.task, **scores), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
