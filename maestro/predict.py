"""Ensemble inference over released checkpoints.

    python -m maestro.predict --pairs examples/pairs_example.csv \
        --checkpoints runs/default/model_fold0.pth runs/default/model_fold1.pth \
        --scaler runs/default/scaler_fold0.joblib --out predictions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import FeatureStore, PairDataset, collate, load_scaler, standardize_cell_line


def load_models(cfg, store, checkpoints, device):
    models = []
    for path in checkpoints:
        model = store.build_model(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model.eval())
    return models


def predict_frame(cfg, frame, checkpoints, scaler=None, device=None, interpret=False):
    device = device or cfg.model["device"]
    frame = frame.copy()
    frame["cell_line"] = frame["cell_line"].map(standardize_cell_line)

    store = FeatureStore(cfg)
    if scaler:
        load_scaler(store, scaler)
    missing_cells = sorted(set(frame["cell_line"]) - set(store.cell_index))
    if missing_cells:
        raise KeyError(f"cell lines absent from the expression matrix: {missing_cells}")

    dataset = PairDataset(store, frame)
    if not dataset.keep.all():
        bad = frame.index[~dataset.keep].tolist()
        raise ValueError(f"invalid SMILES at rows {bad}")

    store.normalized = store.normalized.to(device)
    store.fps = store.fps.to(device)
    loader = DataLoader(dataset, batch_size=cfg.model["batch_size"], shuffle=False,
                        num_workers=0, collate_fn=collate)

    models = load_models(cfg, store, checkpoints, device)
    probs = []
    routing = []
    with torch.no_grad():
        for model in models:
            fold_probs = []
            for cell, d1, d2, _ in loader:
                cell, d1, d2 = cell.to(device), d1.to(device), d2.to(device)
                out = model(store.normalized[cell], store.fps[d1], store.fps[d2], return_interpret=interpret)
                fold_probs.append(torch.sigmoid(out[0].float()).cpu().numpy())
                if interpret:
                    routing.append(out[-1])
            probs.append(np.concatenate(fold_probs))

    frame["probability"] = np.mean(probs, axis=0)
    frame["prediction"] = (frame["probability"] >= 0.5).astype(int)
    return frame, routing


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="assets")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--scaler", default=None)
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument("--gpu", default="0")
    args = parser.parse_args()

    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    cfg = Config(data_dir=args.data_dir)
    for statement in args.set:
        cfg.set(statement)
    frame = pd.read_csv(args.pairs)
    result, _ = predict_frame(cfg, frame, args.checkpoints, scaler=args.scaler)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
