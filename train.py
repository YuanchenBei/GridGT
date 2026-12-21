"""Train GridGT and evaluate the checkpoint selected by validation MSE."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from data import DEFAULT_SEED, GRIDS, FixedGridCollater, PowerGrid, split_indices
from gridgt import GridGT

# (task, grid) -> (lr, max KCL weight, conditioning, hops)
SETTINGS = {
    ("pf", "ieee24"): (0.01, 0.001, "type", 1),
    ("opf", "ieee24"): (0.001, 0.0, "mask", 2),
    ("pf", "ieee39"): (0.001, 0.0, "type", 3),
    ("opf", "ieee39"): (0.001, 0.001, "mask", 1),
}
BATCH_SIZE = 2048
MAX_EPOCHS = 500


def model_config(kcl_max, condition, hops):
    return dict(
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        dropout=0.1,
        bus_type_dim=16,
        s_base_mva=100.0,
        lambda_kcl=kcl_max,
        warmup_steps=200,
        gridgt_cond_emb_mode=condition,
        gridgt_k_hops=hops,
    )


def regression_metrics(target, prediction):
    """Compute MSE and R² over all supervised entries."""
    mse = (prediction - target).square().mean()
    y = target.double()
    residual = prediction.double() - y
    r2 = 1 - residual.square().sum() / (y - y.mean()).square().sum()
    return {"mse": mse.item(), "r2": r2.item()}


@torch.inference_mode()
def test_metrics(model, dataset, device):
    model.eval()
    _, _, ids = split_indices(len(dataset), dataset.seed)
    collate = FixedGridCollater(dataset)
    targets, predictions = [], []
    for chunk in ids.split(64):
        batch = collate(chunk).to(device)
        mask = batch.mask.bool()
        targets.append(batch.y[mask].cpu())
        predictions.append(model(batch)[mask].cpu())
    scores = regression_metrics(torch.cat(targets).double(), torch.cat(predictions).double())
    return dict(cases=len(ids), **scores)


class EpochPatience:
    __slots__ = ("patience", "min_epoch", "counter")

    def __init__(self, patience: int, min_epoch: int = 0):
        self.patience = max(0, int(patience))
        self.min_epoch = max(0, int(min_epoch))
        self.counter = 0

    def step(self, epoch: int, improved: bool) -> bool:
        if self.patience <= 0:
            return False
        if improved:
            self.counter = 0
        else:
            self.counter += 1
        if epoch < self.min_epoch:
            return False
        return self.counter >= self.patience


def write(p, obj):
    tmp = p.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--grid", choices=GRIDS, required=True)
    a.add_argument("--task", choices=["pf", "opf"], required=True)
    a.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    a.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a.add_argument("--lr", type=float)
    a.add_argument("--lambda-kcl", type=float)
    a.add_argument("--conditioning", choices=["mask", "type"])
    a.add_argument("--hops", type=int)
    a.add_argument("--device", default="cpu")
    a.add_argument("--out", type=Path, help="New output directory for this run")
    opt = a.parse_args()
    seed, grid, task = opt.seed, opt.grid, opt.task
    defaults = SETTINGS.get((task, grid), (None, None, None, None))
    lr_init = opt.lr if opt.lr is not None else defaults[0]
    kcl_max = opt.lambda_kcl if opt.lambda_kcl is not None else defaults[1]
    condition = opt.conditioning or defaults[2]
    hops = opt.hops if opt.hops is not None else defaults[3]
    if None in (lr_init, kcl_max, condition, hops):
        a.error("Specify --lr, --lambda-kcl, --conditioning and --hops for this grid.")
    if not (0 < lr_init < float("inf") and 0 <= kcl_max < float("inf") and hops >= 0):
        a.error("Use a positive learning rate and nonnegative KCL weight and hop count.")
    cfg = model_config(kcl_max, condition, hops)
    out = opt.out or Path("runs") / f"{grid}_{task}"
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        a.error(f"{out} already exists. Use --out to select a new directory.")
    device = torch.device(opt.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    ds = PowerGrid(opt.dataset_root, grid, "node" if task == "pf" else "nodeopf4")
    train_ids, val_ids, _ = split_indices(len(ds), ds.seed)
    collate = FixedGridCollater(ds)

    actual = collate(train_ids[:5])
    ref = Batch.from_data_list([ds[i] for i in train_ids[:5].tolist()])
    for key in ref.keys():
        assert torch.equal(ref[key], actual[key]), key
    train = torch.utils.data.DataLoader(
        train_ids.tolist(), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate
    )
    val_loader = torch.utils.data.DataLoader(
        val_ids.tolist(), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate
    )
    model = GridGT(cfg)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_init, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )
    stop = EpochPatience(50, 0)

    @torch.no_grad()
    def validate():
        model.eval()
        targets, predictions = [], []
        for b in val_loader:
            b = b.to(device)
            mask = b.mask.bool()
            targets.append(b.y[mask])
            predictions.append(model(b)[mask])
        return regression_metrics(torch.cat(targets), torch.cat(predictions))

    meta = dict(
        grid=grid,
        task=task,
        seed=seed,
        data_seed=ds.seed,
        config=cfg,
        lr=lr_init,
        batch=BATCH_SIZE,
        epochs=MAX_EPOCHS,
        patience=50,
        weight_decay=5e-5,
    )
    write(out / "run.json", meta)
    print(meta, flush=True)
    best = float("inf")
    t0 = time.time()
    with open(out / "history.jsonl", "x") as stream:
        for epoch in range(MAX_EPOCHS):
            model.train()
            losses = []
            lr = optimizer.param_groups[0]["lr"]
            for b in train:
                b = b.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = model.compute_loss(b, model(b))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
            val = validate()["mse"]
            improved = val < best
            if improved:
                best = val
                best_epoch = epoch
                tmp = out / "best.pending"
                torch.save(dict(net=model.state_dict(), epoch=epoch), tmp)
                tmp.replace(out / "best.pth")
            scheduler.step(val)
            rec = dict(
                epoch=epoch,
                loss=torch.stack(losses).mean().item(),
                val_mse=val,
                lr=lr,
                seconds=time.time() - t0,
            )
            stream.write(json.dumps(rec, allow_nan=False) + "\n")
            stream.flush()
            if epoch % 10 == 0:
                print(rec, flush=True)
            if stop.step(epoch, improved):
                break
    model.load_state_dict(
        torch.load(out / "best.pth", map_location=device, weights_only=True)["net"]
    )
    test = test_metrics(model, ds, device)
    result = dict(
        best_epoch=best_epoch,
        epochs_run=epoch + 1,
        val_mse=best,
        test=test,
        seconds=time.time() - t0,
    )
    write(out / "result.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
