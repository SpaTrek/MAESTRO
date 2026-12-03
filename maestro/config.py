import os
from pathlib import Path

DEFAULT_MODEL = {
    "device": "cuda",
    "num_workers": 4,
    "gene_dim": 12094,
    "latent_dim": 128,
    "bottleneck_dim": 128,
    "use_fp": True,
    "fp_dim": 1024,
    "fp_hidden": 512,
    "dropout_rate": 0.2,
    "use_pathway": True,
    "min_pathway_genes": 5,
    "moe_top_k": 12,
    "temperature": 2.0,
    "moe_routing_noise_std": 0.05,
    "balance_loss_weight": 0.01,
    "use_graph_ode": True,
    "graph_ode_steps": 4,
    "use_pd_router": True,
    "pd_ode_steps": 3,
    "pd_delta_t": 0.1,
    "pd_bypass_heads": 4,
    "use_reconstruction": True,
    "epochs": 100,
    "batch_size": 256,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stop_patience": 10,
    "early_stop_min_delta": 1e-5,
}


class Config:
    """Run configuration. Values are scenario specific; see the supplementary table."""

    def __init__(self, model=None, paths=None, seed=2024, n_splits=5,
                 root=".", data_dir="assets", out_dir="runs/default"):
        self.root = Path(root)
        self.seed = seed
        self.n_splits = n_splits
        self.model = dict(DEFAULT_MODEL)
        if model:
            self.model.update(model)
        self.paths = {
            "expression_csv": str(self.root / data_dir / "expression.csv"),
            "pathway_csv": str(self.root / data_dir / "pathway_gene_matrix.csv"),
            "ppi_laplacian": str(self.root / data_dir / "ppi_laplacian.npy"),
            "split_dir": str(self.root / data_dir / "splits"),
            "pairs_manifest": str(self.root / data_dir / "pairs_train.csv"),
            "output_dir": str(self.root / out_dir),
        }
        if paths:
            self.paths.update(paths)
        os.makedirs(self.paths["output_dir"], exist_ok=True)

    def set(self, statement):
        key, sep, raw = statement.partition("=")
        if not sep:
            raise ValueError(f"expected KEY=VALUE, got {statement!r}")
        key = key.strip()
        value = _coerce(raw.strip())
        if key.startswith("paths."):
            self.paths[key.split(".", 1)[1]] = value
        elif key.startswith("model."):
            self.model[key.split(".", 1)[1]] = value
        elif key in ("seed", "n_splits"):
            setattr(self, key, value)
        else:
            raise KeyError(f"unknown config key: {key}")
        return self

    def to_dict(self):
        return {"seed": self.seed, "n_splits": self.n_splits,
                "model": dict(self.model), "paths": dict(self.paths)}


def _coerce(raw):
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            continue
    return raw
