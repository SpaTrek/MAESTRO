# Data assets

These files are not versioned; download them or rebuild them from the sources
listed below.

## expression.csv

Cell-line transcriptomes, one row per line, first column the cell-line name, all
remaining columns Ensembl gene ids prefixed with `ENSG`. Values are linear
expression (the loader applies `log1p` when the maximum exceeds 50 and then a
gene-wise z-score fitted on the training folds).

Cell-line names are normalised on load: upper-cased, anything after `/`, `(`,
`[` dropped, and `-`, `_`, whitespace removed (`7860` is mapped to `786O`).

## pathway_gene_matrix.csv

Two columns:

- `pathway_id` — pathway name, used as the expert label in the routing outputs;
- `gene_ensembl` — Python list literal of Ensembl ids, e.g.
  `['ENSG00000141510', 'ENSG00000012048']`.

Pathways with fewer than `min_pathway_genes` genes present in the expression
matrix are dropped, and the mask rows are L1-normalised inside the model.

## ppi_laplacian.npy

Square float32 array of size `gene_dim`, columns ordered exactly as the `ENSG`
columns of `expression.csv`. A normalised Laplacian is expected (row sums zero,
non-positive off-diagonal). Only the symmetric part of the product with the
expression vector is used, so either dense `L` or its symmetric normalisation is
acceptable as long as training and inference use the same file.

## pairs_train.csv

`cell_line`, `drug1_smiles`, `drug2_smiles`, `label` where `label` is 1 for
synergy and 0 otherwise. Rows whose SMILES fail to parse, or whose cell line is
absent from the expression matrix, must be removed before training: the dataset
raises on unknown cell lines.

## splits/

`train_fold{k}.txt` and `val_fold{k}.txt`, zero-based integer row indices into
`pairs_train.csv`, one per line. The published results use five folds grouped by
cell line so that no cell line appears in both sides of a split.
