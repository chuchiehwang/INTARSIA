# INTARSIA

![Python](https://img.shields.io/badge/Python-3.10-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12.1-EE4C2C)
![License](https://img.shields.io/badge/License-Apache--2.0-blue)

INTARSIA integrates multiple spatial transcriptomics slices and identifies spatial domains.

## Installation

Requires Linux and an NVIDIA GPU with CUDA 11.3.

```bash
conda create -n intarsia -c conda-forge python=3.10.13 r-base=4.2.3 r-mclust=6.1 pip
conda activate intarsia
pip install -r requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    -f https://data.pyg.org/whl/torch-1.12.1+cu113.html
```

## Example

Place DLPFC sections 151669–151672 under `Datasets/DLPFC/<slice>/`, each containing
`filtered_feature_bc_matrix.h5`, `spatial/tissue_positions_list.csv`, `truth.txt`,
`embeddings_UNI2h.npy` and `image_barcodes_UNI2h.npy`.

Run [`example/02_DLPFC_Donor2.ipynb`](example/02_DLPFC_Donor2.ipynb), or:

```bash
python scripts/run_experiment.py 02_DLPFC_Donor2
```

Results are written to `output/`.
