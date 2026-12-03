import copy
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def best_threshold(y_true, y_prob):
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1 = (2 * precision * recall) / (precision + recall + 1e-8)
    idx = int(np.argmax(f1[:-1]))
    return float(thresholds[idx]), float(f1[idx])


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets):
        smooth = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = self.bce(logits, smooth)
        weight = torch.abs(smooth - torch.sigmoid(logits)) ** self.gamma
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        return (alpha_t * weight * bce).mean()


class EarlyStopper:
    def __init__(self, patience=10, min_delta=1e-5):
        self.patience = patience
        self.min_delta = min_delta
        self.best = -np.inf
        self.counter = 0

    def __call__(self, value):
        if value > self.best + self.min_delta:
            self.best = value
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class ModelEMA:
    def __init__(self, model, decay=0.95, device=None):
        base = model._orig_mod if hasattr(model, "_orig_mod") else model
        self.module = copy.deepcopy(base).eval()
        self.decay = decay
        self.device = device
        if device is not None:
            self.module.to(device)

    def update(self, model):
        base = model._orig_mod if hasattr(model, "_orig_mod") else model
        with torch.no_grad():
            for key, ema_value in self.module.state_dict().items():
                source = base.state_dict()[key].detach()
                if self.device is not None:
                    source = source.to(self.device)
                if ema_value.dtype in (torch.float32, torch.float16, torch.bfloat16):
                    ema_value.mul_(self.decay).add_(source, alpha=1 - self.decay)
                else:
                    ema_value.copy_(source)


def param_groups(model, cfg):
    lr, wd = cfg["learning_rate"], cfg["weight_decay"]
    groups = {"front": [[], []], "ode": [[], []], "decoder": [[], []], "head": [[], []]}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        plain = param.ndim < 2 or "bias" in name
        low = name.lower()
        if any(k in low for k in ("graph_ode", "pd_router")):
            key = "ode"
        elif "gene_decoder" in low:
            key = "decoder"
        elif any(k in low for k in ("drug_enc", "pathway_moe")):
            key = "front"
        else:
            key = "head"
        groups[key][int(plain)].append(param)

    return [
        {"params": groups["front"][0], "weight_decay": 1e-4, "lr": lr},
        {"params": groups["front"][1], "weight_decay": 0.0, "lr": lr},
        {"params": groups["ode"][0], "weight_decay": wd * 0.1, "lr": lr},
        {"params": groups["ode"][1], "weight_decay": 0.0, "lr": lr},
        {"params": groups["decoder"][0], "weight_decay": wd * 2.0, "lr": lr},
        {"params": groups["decoder"][1], "weight_decay": 0.0, "lr": lr},
        {"params": groups["head"][0], "weight_decay": wd * 2.0, "lr": lr},
        {"params": groups["head"][1], "weight_decay": 0.0, "lr": lr},
    ]
