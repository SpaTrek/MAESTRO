# MAESTRO

MAESTRO predicts drug-combination synergy by evolving a drug-conditioned latent
cellular state. The state starts from the cell line transcriptome and is updated
by three modules:

1. **Neural Graph ODE module (GraphODE)** — the expression profile is propagated
   over a PPI Laplacian for a fixed number of Euler steps, with the two drug
   embeddings acting as external forces. The propagated vector defines the
   gene-level latent-state displacement.
2. **Pathway-Guided Sparse Expert Router** — pathway activity is obtained from a
   fixed gene-to-pathway mask; a top-k router selects pathway experts conditioned
   on the drug embedding and the pathway context, yielding pathway selection and
   pathway-routing weights per drug.
3. **Dynamic Synergistic Integrator (PDRouter)** — a recurrent ODE integrates the
   linear and synergy terms and gates them against a pathway-context attention
   branch.

A class-balanced focal loss is optimised with layer-wise parameter groups, EMA
weights and a cosine schedule; the released folds are averaged at inference.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

RDKit is required for Morgan fingerprints. A CUDA device is expected for training;
inference also runs on CPU.

## Data assets

The repository does not ship expression matrices, pathway definitions or PPI
graphs. Place the following under `assets/` (see `assets/README.md` for schemas):

| file | content |
| --- | --- |
| `expression.csv` | rows = cell lines, columns = `ENSG...` gene ids |
| `pathway_gene_matrix.csv` | `pathway_id`, `gene_ensembl` (Python list literal) |
| `ppi_laplacian.npy` | `gene_dim x gene_dim` Laplacian in the same gene order as `expression.csv` |
| `pairs_train.csv` | `cell_line`, `drug1_smiles`, `drug2_smiles`, `label` |
| `splits/train_fold{k}.txt`, `splits/val_fold{k}.txt` | integer row indices |

`gene_dim` and `fp_dim` must match these assets and the released checkpoint
shapes. Model hyperparameters are scenario specific and are reported per scenario
in the supplementary table of the paper; `maestro/config.py` holds neutral
defaults only, and every entry can be overridden on the command line.

## Training

```bash
python -m maestro.train --data-dir assets --out-dir runs/default \
    --folds 0 1 2 3 4 \
    --set model.epochs=120 model.batch_size=512 model.learning_rate=5e-4
```

Each fold writes `model_fold{k}.pth`, `scaler_fold{k}.joblib` and a metrics JSON
under the output directory.

## Inference

```bash
python -m maestro.predict --pairs examples/pairs_example.csv \
    --checkpoints runs/default/model_fold0.pth runs/default/model_fold1.pth \
    --scaler runs/default/scaler_fold0.joblib \
    --out predictions.csv
```

Output columns are the input columns plus `probability` and `prediction`.
Probabilities are the mean over the supplied folds; pass `--scaler` from any fold
(the gene-wise z-score is fitted per fold, but the released folds share the same
gene ordering).

## Model interpretation

`predict_frame(..., interpret=True)` returns the tensors behind the model
interpretation: pathway selection and pathway-routing weights for each drug, gate
weights of the two Dynamic Synergistic Integrator branches, the trajectory of the
drug-conditioned latent cellular state, and the effective gene-level
latent-state displacement. These outputs are meant to be read as model-derived
hypotheses rather than as measured mechanism.

## Terminology

| manuscript term | code identifier |
| --- | --- |
| MAESTRO | `MAESTRO` |
| Neural Graph ODE module (GraphODE) | `NeuralGraphODE` (`model.graph_ode`) |
| Pathway-Guided Sparse Expert Router | `PathwayGuidedExpertRouter` (`model.pathway_moe`) |
| Dynamic Synergistic Integrator (PDRouter) | `DynamicSynergisticIntegrator` (`model.pd_router`) |
| drug-conditioned latent cellular state | output of `model.pd_router`, `latent_fusion` in the interpretation dict |
| gene-level latent-state displacement | `graph_ode_delta`, `graph_delta_norm` |
| pathway-routing weights | `d1_weights`, `d2_weights` |
| pathway selection | `d1_indices`, `d2_indices` |
| model interpretation / model-derived hypotheses | `predict_frame(..., interpret=True)` |

Submodule attribute names (`graph_ode`, `pathway_moe`, `pd_router`) and the keys of
the interpretation dict are kept stable so that released checkpoints and existing
analysis scripts keep working.

## Layout

```
maestro/
  config.py    run configuration and overrides
  data.py      feature store, dataset, collate, scaler I/O
  model.py     NeuralGraphODE, PathwayGuidedExpertRouter, DynamicSynergisticIntegrator
  utils.py     metrics, focal loss, EMA, optimiser groups
  train.py     cross-validation CLI
  predict.py   ensemble inference CLI
examples/pairs_example.csv
```

## License

MIT, see `LICENSE`.
