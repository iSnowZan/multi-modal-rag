# multi-modal-rag

PyTorch contrastive learning training and embedding visualization notebook for MNIST digit pairs.

## Overview

This repository contains [MultiModal_Rag_Training.ipynb](MultiModal_Rag_Training.ipynb), a Jupyter notebook that trains a convolutional neural network (`Network`) using a cosine-similarity contrastive loss (`ContrastiveLoss`) on MNIST digit pairs, saves per-epoch model checkpoints, and visualizes the learned 64-dimensional embeddings using 3D PCA and 2D UMAP projections.

> **Note:** Despite the repository and notebook name (`multi-modal-rag` / `MultiModal_Rag_Training.ipynb`), the current implementation is a single-modality MNIST contrastive learning workflow.

## Tech Stack

- **Language:** Python 3.12 (per notebook `language_info` metadata: `3.12.3`)
- **Deep Learning:** PyTorch (`torch`, `torchvision`)
- **Data Processing:** NumPy, pandas, tqdm
- **Dimensionality Reduction & Visualization:** scikit-learn (`PCA`), `umap-learn` (`umap`, `umap.plot`), Plotly (`plotly.graph_objs`, `plotly.io`), Matplotlib, IPython (`Image`, `Video`)
- **Notebook Environment:** Jupyter (`ipykernel`)

## Features

- [x] Loads `digit-recognizer/train.csv` and splits it into training (`41,000` samples) and validation (`1,000` samples) sets via `MNISTDataset`
- [x] Preprocesses images with `ToPILImage()`, `ToTensor()`, and `Normalize(0.5, 0.5)` and wraps them in PyTorch `DataLoader`s (`trainLoader`, `valLoader`)
- [x] Visualizes sample anchor and contrastive (`+/-`) image pairs (`show_images`)
- [x] Defines a CNN encoder (`Network`) with two `Conv2d` + `BatchNorm2d` + `ReLU` + `MaxPool2d` + `Dropout(0.3)` blocks and two linear layers outputting 64-dimensional embeddings
- [x] Defines `ContrastiveLoss` using `nn.CosineSimilarity(dim=-1, eps=1e-7)` and `nn.MSELoss` against target pair distances
- [x] Trains for 10 epochs (`train_model`) with `Adam` (`lr=1e-3`) and `StepLR` (`step_size=7, gamma=0.3`), saving `checkpoints/model_epoch_{epoch}.pt` after each epoch
- [x] Loads the latest checkpoint (`load_model_from_checkpoint`) with `weights_only=True` when `train = False`
- [x] Plots the training loss curve, extracts anchor embeddings, and renders 3D PCA (Plotly) and 2D UMAP (cosine and Euclidean) visualizations

## Project Structure

```text
multi-modal-rag/
├── MultiModal_Rag_Training.ipynb   # Main training, checkpointing, and visualization notebook
├── .gitignore                      # Git ignore rules for Python, Jupyter, datasets, and checkpoints
└── README.md                       # Project documentation
```

### External Files Referenced by the Notebook (Not Tracked)

The notebook expects the following local files/directories to be present when executed:

- `mnist_dataset.py` — Must define `MNISTDataset` (imported via `from mnist_dataset import MNISTDataset`)
- `digit-recognizer/train.csv` — MNIST training CSV (e.g., Kaggle Digit Recognizer format)
- `checkpoints/` — Created automatically by the notebook to store `model_epoch_{epoch}.pt`
- `images/loss-curve.png` — Displayed when running with `train = False`
- `contrastive_Training_100.mp4` — Referenced in the final video display cell

## Prerequisites

- Python 3.12 (tested with `3.12.3` in notebook metadata)
- Jupyter Notebook or JupyterLab (`ipykernel`)
- Optional CUDA-capable GPU (falls back to `cpu` automatically if `torch.cuda.is_available()` is `False`)
- Local `mnist_dataset.py` module and `digit-recognizer/train.csv` dataset

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/iSnowZan/multi-modal-rag.git
   cd multi-modal-rag
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the libraries imported by `MultiModal_Rag_Training.ipynb` (no `requirements.txt` is currently included in the repository):
   ```bash
   pip install torch torchvision numpy pandas matplotlib tqdm scikit-learn umap-learn plotly ipython jupyter
   ```

## Running the Notebook

1. Ensure `mnist_dataset.py` and `digit-recognizer/train.csv` are placed in the repository root.
2. Launch Jupyter:
   ```bash
   jupyter notebook MultiModal_Rag_Training.ipynb
   ```
3. In Cell 12, set `train = True` to train from scratch and save checkpoints to `checkpoints/`, or `train = False` to load the highest-epoch checkpoint via `load_model_from_checkpoint()`.

## Troubleshooting

- **Missing `mnist_dataset` or `digit-recognizer/train.csv`:** Neither file is currently committed to the repository. Add them to the project root before running the notebook.
- **Cell 19 `ValueError` on `Video("contrastive_Training_100.mp4", height=500)`:** IPython raises `ValueError: To embed videos, you must pass embed=True` unless `embed=True` or `url=...` is passed (and `contrastive_Training_100.mp4` is present).
- **Large validation loader unused:** `valLoader` is initialized in Cell 3, but `train_model` only iterates over `trainLoader`.
- **Training vs. eval mode during encoding:** When `train = True`, `model.eval()` is not called before encoding `trainLoader` in Cell 14 (`load_model_from_checkpoint()` does call `net.eval()`).
