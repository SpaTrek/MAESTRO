"""Cross-validated training.

    python -m maestro.train --data-dir assets --folds 0 1 2 3 4 \
        --set model.epochs=120 model.batch_size=512
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config
from .data import FeatureStore, PairDataset, collate, save_scaler, standardize_cell_line
from .utils import (EarlyStopper, FocalLoss, ModelEMA, best_threshold, metrics,
                    param_groups, set_seed)


def split_indices(split_dir, fold):
    train = np.atleast_1d(np.loadtxt(Path(split_dir) / f"train_fold_{fold}.txt", dtype=int))
    val = np.atleast_1d(np.loadtxt(Path(split_dir) / f"val_fold_{fold}.txt", dtype=int))
    return train, val


def run_fold(cfg, store, frame, train_idx, val_idx, fold):
    device = cfg.model["device"]
    out_dir = Path(cfg.paths["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    store.fit_scaler(train_idx)
    save_scaler(store, out_dir / f"scaler_fold{fold}.joblib")

    train_loader = DataLoader(PairDataset(store, frame.iloc[train_idx]), batch_size=cfg.model["batch_size"],
                              shuffle=True, num_workers=cfg.model["num_workers"], collate_fn=collate,
                              drop_last=True)
    val_loader = DataLoader(PairDataset(store, frame.iloc[val_idx]), batch_size=cfg.model["batch_size"],
                            shuffle=False, num_workers=cfg.model["num_workers"], collate_fn=collate)

    store.normalized = store.normalized.to(device)
    store.fps = store.fps.to(device)

    model = store.build_model(device)
    ema = ModelEMA(model, decay=0.95, device=device)

    criterion = FocalLoss(alpha=0.8, gamma=2.0)
    optimizer = torch.optim.AdamW(param_groups(model, cfg.model), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.model["epochs"])
    stopper = EarlyStopper(cfg.model["early_stop_patience"], cfg.model["early_stop_min_delta"])
    best_path = out_dir / f"model_fold{fold}.pth"
    best_score = -np.inf

    for epoch in range(cfg.model["epochs"]):
        model.train()
        for cell, d1, d2, label in train_loader:
            cell, d1, d2, label = cell.to(device), d1.to(device), d2.to(device), label.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                logits, recon, _, bal_loss, _ = model(store.normalized[cell], store.fps[d1], store.fps[d2])
                loss = criterion(logits, label)
                if recon is not None:
                    loss = loss + cfg.model.get("recon_loss_weight", 0.1) * nn.functional.mse_loss(
                        recon.float(), store.normalized[cell].float())
                if torch.is_tensor(bal_loss):
                    loss = loss + cfg.model["balance_loss_weight"] * bal_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)

        scheduler.step()

        model.eval()
        probs, labels = [], []
        with torch.no_grad():
            for cell, d1, d2, label in val_loader:
                cell, d1, d2 = cell.to(device), d1.to(device), d2.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    logits, _, _, _, _ = ema.module(store.normalized[cell], store.fps[d1], store.fps[d2])
                probs.append(torch.sigmoid(logits.float()).cpu())
                labels.append(label)
        probs = torch.cat(probs).numpy()
        labels = torch.cat(labels).numpy()
        score = metrics(labels, probs)["auprc"]

        if score > best_score:
            best_score = score
            torch.save(ema.module.state_dict(), best_path)
        if stopper(score):
            break

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    model.eval()
    final_probs, final_labels = [], []
    with torch.no_grad():
        for cell, d1, d2, label in val_loader:
            cell, d1, d2 = cell.to(device), d1.to(device), d2.to(device)
            logits, _, _, _, _ = model(store.normalized[cell], store.fps[d1], store.fps[d2])
            final_probs.append(torch.sigmoid(logits.float()).cpu())
            final_labels.append(label)
    probs = torch.cat(final_probs).numpy()
    labels = torch.cat(final_labels).numpy()

    threshold, _ = best_threshold(labels, probs)
    result = metrics(labels, probs, threshold)
    result["threshold"] = threshold
    result["fold"] = fold
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="assets")
    parser.add_argument("--out-dir", default="runs/default")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override a config entry, e.g. model.epochs=120")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cfg = Config(data_dir=args.data_dir, out_dir=args.out_dir)
    for statement in args.set:
        cfg.set(statement)
    set_seed(cfg.seed)

    frame = pd.read_csv(cfg.paths["pairs_manifest"])
    frame["cell_line"] = frame["cell_line"].map(standardize_cell_line)
    store = FeatureStore(cfg)

    results = []
    for fold in args.folds:
        train_idx, val_idx = split_indices(cfg.paths["split_dir"], fold)
        results.append(run_fold(cfg, store, frame, train_idx, val_idx, fold))

    table = pd.DataFrame(results).set_index("fold")
    print(table.to_string(float_format="%.4f"))
    print(table.mean().to_frame("mean").to_string(float_format="%.4f"))
    (Path(cfg.paths["output_dir"]) / "cv_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
