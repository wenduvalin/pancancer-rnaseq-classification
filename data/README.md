# Data

This folder is intentionally empty in version control (see `.gitignore`) — the raw dataset is ~206 MB, too large for a standard Git repository.

## Download instructions

1. Go to the UCI Machine Learning Repository: **Gene Expression Cancer RNA-Seq Data Set**
   https://archive.ics.uci.edu/ml/datasets/gene+expression+cancer+RNA-Seq
2. Download and extract the archive.
3. Place the two files here as:
   - `data/data.csv`   — gene expression matrix (801 samples × 20,531 genes)
   - `data/labels.csv` — cancer type label per sample

## Expected format

`data.csv`: first column is the sample ID, remaining columns are `gene_0` ... `gene_20530` (raw expression values).

`labels.csv`: first column is the sample ID (matching `data.csv`), second column `Class` with one of: `BRCA`, `COAD`, `KIRC`, `LUAD`, `PRAD`.
