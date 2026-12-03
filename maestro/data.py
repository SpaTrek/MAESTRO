import ast
import re

import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from torch.utils.data import Dataset

from .model import MAESTRO


def standardize_cell_line(name):
    s = str(name).upper().strip()
    s = re.split(r"[/()\[\]]", s)[0].strip()
    s = re.sub(r"[-_\s]", "", s)
    return "786O" if s == "7860" else s


class FeatureStore:
    """Cell-line expression, Morgan fingerprints, pathway mask and PPI Laplacian."""

    def __init__(self, cfg, fit_rows=None):
        self.model_cfg = cfg.model
        self.paths = cfg.paths

        expr = pd.read_csv(self.paths["expression_csv"], dtype={0: str})
        expr.rename(columns={expr.columns[0]: "cell_line"}, inplace=True)
        expr["cell_line"] = expr["cell_line"].map(standardize_cell_line)
        expr = expr.drop_duplicates("cell_line").set_index("cell_line")

        self.genes = sorted(c for c in expr.columns if c.startswith("ENSG"))
        self.gene_index = {g: i for i, g in enumerate(self.genes)}
        values = expr[self.genes].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
        if values.max() > 50:
            values = np.log1p(values)

        self.raw = torch.from_numpy(values)
        self.cell_index = {name: i for i, name in enumerate(expr.index)}
        self.fit_scaler(fit_rows)

        self.fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=self.model_cfg["fp_dim"])
        self.drug_index = {}
        self._fp_rows = []

        self.pathway_mask, self.pathway_names = self._load_pathways()
        self.laplacian = self._load_laplacian()

    def fit_scaler(self, fit_rows=None):
        rows = torch.arange(self.raw.shape[0]) if fit_rows is None else torch.as_tensor(fit_rows)
        block = self.raw[torch.unique(rows)]
        self.mean = block.mean(dim=0)
        self.std = block.std(dim=0)
        self.std[self.std == 0] = 1.0
        self.normalized = (self.raw - self.mean) / (self.std + 1e-5)

    def _load_pathways(self):
        path = self.paths.get("pathway_csv")
        if not self.model_cfg.get("use_pathway") or not path:
            return None, []
        frame = pd.read_csv(path, converters={"gene_ensembl": ast.literal_eval})
        dim = self.model_cfg["gene_dim"]
        min_genes = self.model_cfg.get("min_pathway_genes", 5)
        masks, names = [], []
        for _, row in frame.iterrows():
            vec = np.zeros(dim, dtype=np.float32)
            hits = [self.gene_index[g] for g in row["gene_ensembl"] if g in self.gene_index]
            if len(hits) >= min_genes:
                vec[hits] = 1.0
                masks.append(vec)
                names.append(row["pathway_id"])
        return torch.tensor(np.stack(masks), dtype=torch.float32), names

    def _load_laplacian(self):
        path = self.paths.get("ppi_laplacian")
        if not self.model_cfg.get("use_graph_ode") or not path:
            return None
        matrix = np.load(path) if str(path).endswith(".npy") else pd.read_csv(path, index_col=0).values
        return torch.tensor(matrix, dtype=torch.float32)

    def encode_smiles(self, smiles):
        for smi in smiles:
            if not isinstance(smi, str) or smi in self.drug_index:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            self.drug_index[smi] = len(self._fp_rows)
            self._fp_rows.append(self.fp_gen.GetFingerprintAsNumPy(mol).astype(np.float32))
        self.fps = torch.tensor(np.stack(self._fp_rows))
        return np.array([self.drug_index.get(s, -1) for s in smiles], dtype=int)

    def build_model(self, device):
        model = MAESTRO(
            pathway_mask=self.pathway_mask.to(device) if self.pathway_mask is not None else None,
            ppi_laplacian=self.laplacian.to(device) if self.laplacian is not None else None,
            pathway_names=self.pathway_names,
            cfg=self.model_cfg,
        )
        return model.to(device)


class PairDataset(Dataset):
    def __init__(self, store, frame):
        self.store = store
        self.cell = frame["cell_line"].map(store.cell_index).astype(int).values
        self.d1 = store.encode_smiles(frame["drug1_smiles"].tolist())
        self.d2 = store.encode_smiles(frame["drug2_smiles"].tolist())
        self.keep = (self.d1 >= 0) & (self.d2 >= 0)
        self.labels = frame["label"].values.astype(np.float32) if "label" in frame else None

    def __len__(self):
        return len(self.cell)

    def __getitem__(self, i):
        label = 0.0 if self.labels is None else float(self.labels[i])
        return self.cell[i], self.d1[i], self.d2[i], label


def collate(batch):
    cell, d1, d2, label = zip(*batch)
    return (torch.tensor(cell, dtype=torch.long), torch.tensor(d1, dtype=torch.long),
            torch.tensor(d2, dtype=torch.long), torch.tensor(label, dtype=torch.float32))


def save_scaler(store, path):
    joblib.dump({"mean": store.mean.numpy(), "std": store.std.numpy(), "genes": store.genes}, path)


def load_scaler(store, path):
    blob = joblib.load(path)
    store.mean = torch.tensor(blob["mean"], dtype=torch.float32)
    store.std = torch.tensor(blob["std"], dtype=torch.float32)
    store.normalized = (store.raw - store.mean) / (store.std + 1e-5)
