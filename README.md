# MultiModal_Rag_Training (`multi-modal-rag`)

PyTorch contrastive learning training, checkpoint management, and embedding visualization notebook on MNIST digit pairs, adapted from Lesson 1 (*Overview of Multimodality*) of the DeepLearning.AI course *Building Multimodal Search and RAG*.

---

## Overview

[MultiModal_Rag_Training.ipynb](MultiModal_Rag_Training.ipynb) trains a convolutional neural network (`Network`) to map 28×28 MNIST digit images into a 64-dimensional embedding space using a cosine-similarity contrastive loss (`ContrastiveLoss`), persists per-epoch checkpoints and loss plots, generates an epoch-by-epoch embedding animation (`contrastive_Training_100.mp4`), and visualizes the learned vector space with 3D PCA (Plotly) and 2D UMAP plots.

> **Note:** Although the repository and notebook are named `multi-modal-rag` / `MultiModal_Rag_Training.ipynb`, this notebook implements the foundational single-modality MNIST contrastive representation learning exercise from Lesson 1 rather than a multi-modal vector-database RAG pipeline.

---

## Learning Reference

This notebook is adapted from the DeepLearning.AI course lesson:

- **Course:** *Building Multimodal Search and RAG — Overview of Multimodality*
- **Lesson Video:** https://learn.deeplearning.ai/courses/building-multimodal-search-and-rag/lesson/ddx5y/overview-of-multimodality

---

## Prerequisites

- **Python:** Python 3.14 (verified in `.venv` running `3.14.7`; earlier notebook metadata also ran on `3.12.3`)
- **Package Manager:** `uv` or `pip` (with `venv`)
- **Jupyter:** Jupyter Notebook, JupyterLab, or VS Code with the Python & Jupyter extensions
- **System / Media Tooling:** `ffmpeg` (available via system `/usr/bin/ffmpeg` or `imageio-ffmpeg`) for saving `contrastive_Training_100.mp4`
- **Hardware:** Runs on **CPU** automatically when CUDA is unavailable (`device = 'cpu'` fallback); uses `cuda:0` automatically if a CUDA-capable GPU is available
- **Local Data & Helper Module (not tracked in Git):**
  - `mnist_dataset.py` (defines `MNISTDataset`)
  - `digit-recognizer/train.csv` (MNIST training CSV with `label` + 784 pixel columns)

---

## Dependencies

No `requirements.txt`, `pyproject.toml`, or `environment.yml` is currently tracked in the repository. The packages below were verified from the notebook imports and the working `.venv` environment (Python `3.14.7`):

| Package | Role in Notebook | Version Observed in `.venv` |
|---|---|---|
| `torch` | CNN model, loss, optimizer, LR scheduler, `DataLoader` | `2.15.0` |
| `torchvision` | Image transforms (`ToPILImage`, `ToTensor`, `Normalize`) | `0.29.2` |
| `numpy` | Array manipulation and embedding conversion | `2.5.5` |
| `pandas` | Loading `digit-recognizer/train.csv` | `3.1.2` |
| `matplotlib` | Image grids, loss curve plotting, `FuncAnimation` video export | `3.11.2` |
| `tqdm` | Progress bars for dataset prep, training, and encoding | `4.70.1` |
| `scikit-learn` | `PCA` (3D scatter and 2D animation frames) | `1.9.1` |
| `umap-learn` | 2D UMAP projection (`cosine` and Euclidean metrics) | `0.6.0` |
| `datashader`, `bokeh`, `holoviews`, `scikit-image`, `colorcet` | Required by `umap.plot.points(...)` (`umap-learn[plot]`) | `0.19.1` / `3.10.2` / `1.23.2` / `0.26.0` / `3.2.1` |
| `plotly` | Interactive 3D PCA scatter plot (`go.Scatter3d`) | `7.2.0` |
| `nbformat` | Required (`>=4.2.0`) by Plotly's `fig.show()` renderer | `5.11.1` |
| `ipython` / `ipykernel` | Notebook execution, `Image`, and `Video` display | `9.19.1` / `7.4.0` |
| `imageio-ffmpeg` | Bundled `ffmpeg` binary if system `ffmpeg` is absent | `0.8.2` |

---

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

3. Install the required packages (using `uv` or `pip`):
   ```bash
   uv pip install --python .venv/bin/python torch torchvision numpy pandas matplotlib tqdm scikit-learn "umap-learn[plot]" plotly "nbformat>=4.2.0" ipykernel imageio-ffmpeg
   ```
   Or with `pip`:
   ```bash
   pip install torch torchvision numpy pandas matplotlib tqdm scikit-learn "umap-learn[plot]" plotly "nbformat>=4.2.0" ipykernel imageio-ffmpeg
   ```

4. Ensure `mnist_dataset.py` and `digit-recognizer/train.csv` are present in the repository root before executing the notebook.

---

## Environment Variables

No environment variables, API keys, tokens, or external service credentials are used or required by this notebook. Everything executes locally.

---

## Running the Notebook: First-Run & Epoch Requirement

> **CRITICAL:** Unlike the original course environment (which pre-bundled a 100-epoch `checkpoints/model_epoch_99.pt` file), **a fresh clone of this repository has no saved checkpoints** (`checkpoints/` and `*.pt` are ignored in `.gitignore`).

Cell 12 uses the `train` boolean flag to switch between **training** and **checkpoint loading**:

```text
FIRST RUN (or when checkpoints/ is empty)
→ Set `train = True` in Cell 12
→ Run the notebook sequentially through Cell 12 (`train_model(epoch_count=10, lr=1e-3)`)
→ Verify `checkpoints/model_epoch_0.pt` ... `checkpoints/model_epoch_9.pt` exist
→ Cell 13 saves `images/loss-curve.png`

SUBSEQUENT RUNS (after checkpoints exist)
→ Set `train = False` in Cell 12
→ Skip re-training; `load_model_from_checkpoint()` loads the highest-epoch checkpoint (e.g., `checkpoints/model_epoch_9.pt`)
→ Execute the remaining visualization cells (Cells 13–20)
```

### Detailed Behavior

- **What must run on the first execution:** `train = True` triggers `train_model(epoch_count=10, lr=1e-3)` in Cell 12, which trains `Network` for 10 epochs (`0`–`9`) over `trainLoader` (`2,563` batches/epoch) and saves `checkpoints/model_epoch_{epoch}.pt` at the end of each epoch.
- **What happens if you skip the first run:** Running with `train = False` when `checkpoints/` has no `model_epoch_*.pt` files causes `load_model_from_checkpoint()` to raise:
  ```text
  FileNotFoundError: No checkpoints found in 'checkpoints/'. Run with train = True first.
  ```
- **Where artifacts are stored:**
  - Model weights: `checkpoints/model_epoch_0.pt` ... `checkpoints/model_epoch_9.pt`
  - Loss plot: `images/loss-curve.png` (saved when `train = True`)
  - Training animation: `contrastive_Training_100.mp4` (generated in Cell 19 from all `checkpoints/model_epoch_*.pt` files)
  - Plotly HTML outputs: `iframe_figures/figure_*.html` (written by `pio.renderers.default = 'iframe'`)
- **Kernel restart vs. new machine:**
  - **Restarting the kernel / reopening the notebook on the same machine:** Checkpoints persist on disk in `checkpoints/`, so you can keep `train = False` and re-run from Cell 0.
  - **Moving to another machine / fresh clone:** Because `checkpoints/` and `*.pt` are git-ignored, you must repeat the **First Run (`train = True`)** unless you copy `checkpoints/` over.

---

## Execution Order

The notebook **must be executed sequentially from Cell 0 to Cell 20** (state such as `device`, `trainLoader`, `valLoader`, `checkpoint_dir`, `model`, `encoded_data`, `labels`, and `encoded_data_3d` is shared across cells):

1. **Cell 0–1 (Setup & Imports):** Suppresses warnings and imports PyTorch, data/plotting libraries, and `MNISTDataset`.
2. **Cell 2–4 (Data Preparation & Inspection):** Reads `digit-recognizer/train.csv`, builds `dataset` (`41,000` train) and `val_dataset` (`1,000` val), creates `trainLoader` and `valLoader`, and displays sample anchor vs. `+/-` pairs.
3. **Cell 5–9 (Architecture, Loss & Checkpoint Dir):** Defines `Network`, `ContrastiveLoss`, selects `device` (`cuda:0` or `cpu`), sets Cell 8 module-level variables (unused by the active `train_model`), and ensures `checkpoints/` exists.
4. **Cell 10–11 (Training & Loader Functions):** Defines `train_model` and `load_model_from_checkpoint`.
5. **Cell 12 (First-Run / Epoch Gate — Do Not Skip):** Sets `train = True` (first run) or `train = False` (subsequent runs) to produce `model`.
6. **Cell 13 (Loss Curve):** Plots and saves `images/loss-curve.png` (`train = True`), or displays it if present (`train = False`).
7. **Cell 14 (Embedding Extraction):** Encodes all `trainLoader` anchors into `encoded_data` (`(41000, 64)`) and `labels`.
8. **Cell 15–18 (PCA & UMAP Visualizations):** Reduces `encoded_data` to 3D via `PCA`, renders an interactive Plotly 3D scatter plot, and plots 2D UMAP projections (`metric='cosine'` and default Euclidean).
9. **Cell 19–20 (Training Animation & Playback):** Builds `contrastive_Training_100.mp4` across all saved checkpoints using `valLoader` + 2D PCA + `ffmpeg`, then embeds and plays it via `IPython.display.Video(..., embed=True)`.

---

## Running with Jupyter Notebook / JupyterLab

1. Activate your virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Install JupyterLab or Notebook if not already installed:
   ```bash
   uv pip install --python .venv/bin/python jupyterlab notebook
   ```
3. Start JupyterLab or Jupyter Notebook from the repository root:
   ```bash
   jupyter lab
   # or: jupyter notebook MultiModal_Rag_Training.ipynb
   ```
4. Open [MultiModal_Rag_Training.ipynb](MultiModal_Rag_Training.ipynb) and select the `.venv` kernel (`Python 3` from `.venv/bin/python`).
5. On your **first run**, set `train = True` in Cell 12 and run all cells sequentially (`Run → Run All Cells`).
6. Confirm `checkpoints/model_epoch_0.pt` through `checkpoints/model_epoch_9.pt` are created.
7. On **subsequent runs**, set `train = False` in Cell 12 and run all cells sequentially.

---

## Running with VS Code

1. Install the **Python** (`ms-python.python`) and **Jupyter** (`ms-toolsai.jupyter`) extensions in VS Code.
2. Open the repository folder in VS Code and open [MultiModal_Rag_Training.ipynb](MultiModal_Rag_Training.ipynb).
3. Select the interpreter/kernel: click **Select Kernel** in the top-right of the notebook editor → **Python Environments** → choose `.venv (Python 3.14.7)`.
4. Run cells sequentially from top to bottom (or click **Run All**).
5. **First run:** Set `train = True` in Cell 12, run through training, and verify `checkpoints/model_epoch_*.pt` appears in the Explorer.
6. **Subsequent runs:** Change `train = False` in Cell 12 and run cells sequentially.
7. **Restarting when installing packages:** If you install a package (such as `nbformat`) while a kernel is already running, click **Restart** in the notebook toolbar (`Ctrl+Shift+P` → `Jupyter: Restart Kernel`) so libraries like `plotly` re-detect newly installed optional dependencies.
8. **VS Code-specific behavior:**
   - Because `pio.renderers.default = 'iframe'` is set in Cell 1, Plotly renders into `iframe_figures/figure_*.html` files in the workspace.
   - `num_workers=0` is configured in Cell 3 specifically to prevent Python 3.14 `forkserver` file-descriptor errors (`ValueError: too many fds`) inside VS Code's Jupyter kernel.

---

## Running with Other IDEs

- **Cursor:** Uses the same VS Code Jupyter extension and `.venv` kernel selection flow; behavior matches the VS Code instructions above.
- **PyCharm:** Not specifically tested. Supports `.ipynb` files when configured with the `.venv` Python interpreter.
- **Google Colab:** Not specifically tested. Requires uploading `MultiModal_Rag_Training.ipynb`, `mnist_dataset.py`, and `digit-recognizer/train.csv` into the Colab working directory (and installing `umap-learn[plot]` if not preinstalled).

---

## Restart / Re-run Behavior

| Scenario | What Happens | What Needs to Be Repeated |
|---|---|---|
| **Kernel is restarted** | In-memory variables (`model`, `trainLoader`, `encoded_data`, `labels`) are cleared; `checkpoints/` remains on disk. | Re-run Cells `0`–`11`, keep `train = False` in Cell 12, then run Cells `13`–`20`. |
| **Notebook is closed and reopened** | Saved cell outputs remain visible, but Python runtime state is gone. | Same as kernel restart: re-run from Cell 0 with `train = False` (if checkpoints exist). |
| **`.venv` environment is recreated** | Installed packages are lost; `checkpoints/` on disk is preserved. | Re-install dependencies, select the new `.venv` kernel, and run with `train = False`. |
| **Moved to a new machine / fresh clone** | `checkpoints/`, `images/`, and `contrastive_Training_100.mp4` are absent (not tracked in Git). | Install dependencies, supply `mnist_dataset.py` + `digit-recognizer/train.csv`, and run **First Run (`train = True`)**. |
| **`checkpoints/` is deleted** | `load_model_from_checkpoint()` raises `FileNotFoundError` when `train = False`. | Set `train = True` in Cell 12 and re-run training to regenerate checkpoints. |
| **Training is repeated (`train = True`)** | Overwrites `checkpoints/model_epoch_0.pt`..`model_epoch_9.pt` and `images/loss-curve.png`. | Re-run Cell 14–20 to update embeddings, plots, and `contrastive_Training_100.mp4`. |
| **`train` flag is changed (`True` ↔ `False`)** | `True` trains a new `Network` and sets `model`; `False` loads the highest-epoch checkpoint in `eval()` mode. | Re-run Cell 12 and downstream Cells 13–20. |

---

## Changes from the Course Implementation

### Environment / Setup
- **Removed classroom prose & `accelerate` note → Kept code-only notebook + `glob`/`re`/`tqdm` imports:**
  - *Original behavior:* Included DeepLearning.AI classroom markdown instructions, `!pip install -q accelerate torch` notes, and `from tqdm.notebook import tqdm`.
  - *Modified behavior:* Removed markdown cells, added `import glob` and `import re`, and switched to `from tqdm import tqdm`.
  - *Reason/impact:* `glob` and `re` are required by dynamic checkpoint selection and video frame sorting; `tqdm` works across standard Jupyter, VS Code, and terminal environments without requiring `ipywidgets`.

### Data / Processing
- **`DataLoader` worker configuration (Cell 3):**
  - *Original behavior:* `trainLoader` and `valLoader` set `num_workers=2` and `prefetch_factor=100`.
  - *Modified behavior:* Changed to `num_workers=0` and commented out `# prefetch_factor=100` on both loaders.
  - *Reason/impact:* Prevents `ValueError: too many fds` from Python 3.14's `multiprocessing` `forkserver` inside the Jupyter kernel (PyTorch requires `prefetch_factor` to be omitted when `num_workers=0`).

### Contrastive Loss Implementation

The current notebook does not use the original contrastive-loss training/orchestration implementation from the course material. While the `ContrastiveLoss` class definition in Cell 6 (`nn.CosineSimilarity(dim=-1, eps=1e-7)` followed by `nn.MSELoss()(score, distance)`) matches the course formula, the contrastive-loss training pipeline in Cell 10 (`train_model`) and checkpoint setup in Cells 11–12 have been modified:

- **What the current implementation uses:** `train_model(epoch_count=10, lr=1e-3)` in Cell 10 instantiates `loss_function = ContrastiveLoss()`, `net = Network().to(device)`, `optimizer = optim.Adam(net.parameters(), lr=1e-3)`, and `scheduler = optim.lr_scheduler.StepLR(...)` inside the training function, enables `net.train()`, accumulates scalar `loss.item()`, and saves 10-epoch checkpoints (`checkpoints/model_epoch_0.pt`..`model_epoch_9.pt`).
- **How it differs from the original:** The original course `train_model` (preserved commented out in Cell 10) created a local `net = Network()` without moving it to `device` or calling `net.train()`, reused Cell 8's global `loss_function`, `optimizer` (`lr=0.005`), and `scheduler` (which were bound to Cell 7's `net`), and paired with a pre-trained 100-epoch checkpoint (`checkpoints/model_epoch_99.pt`) in Cell 11. The exact reason for changing the default learning rate from `0.005` to `1e-3` cannot be verified from the notebook or commit history.
- **Why it matters:** Optimizer parameter binding, learning rate (`1e-3` vs. `0.005`), `net.train()` mode (`Dropout(0.3)` / `BatchNorm2d`), and training duration (`10` vs. `100` epochs) directly affect loss trajectories, learned 64-dimensional embeddings, and downstream PCA/UMAP visualizations compared to the course video.
- **Note on the course's `ContrastiveLoss` formulation:** Cell 6's `ContrastiveLoss` also does **not** implement the classic margin-based contrastive loss (Hadsell et al.) or InfoNCE/CLIP-style batch contrastive loss; it uses `MSELoss(CosineSimilarity, {1.0, 0.0})` as a simplified Lesson 1 proxy (detailed in the guide below).

For a detailed explanation of the contrastive-loss difference and the exact notebook cells that need to be changed to restore the original implementation, see:

[Contrastive Loss Changes & Restoration Guide](docs/CONTRASTIVE_LOSS_CHANGES.md)

### Model / Training
- **Fixed `train_model` device placement, optimizer binding, and loss tracking (Cell 10):**
  - *Original behavior:* `train_model(epoch_count=10)` instantiated a fresh `net = Network()` inside the function while still referencing the module-level `optimizer`, `scheduler`, and `loss_function` from Cell 8 (which were bound to the *outer* `net` from Cell 7); did not move `net` to `device`; did not call `net.train()`; accumulated tensor `epoch_loss += loss`.
  - *Modified behavior:* Commented out the original `train_model` and replaced it with `train_model(epoch_count=10, lr=1e-3)` that creates `net = Network().to(device)`, creates `optimizer`, `scheduler`, and `loss_function` bound to that `net`, calls `net.train()` per epoch, logs the current learning rate, and accumulates scalar `epoch_loss += loss.item()`.
  - *Reason/impact:* Ensures gradient updates actually optimize the network being trained, enables GPU execution when CUDA is available, activates `BatchNorm2d`/`Dropout` training behavior, and avoids retaining computation graphs across batches. Note that Cell 8's `optimizer` (`lr=0.005`), `loss_function`, and `scheduler` remain in the notebook but are no longer used by `train_model` (which defaults to `lr=1e-3`).

### Execution / Runtime & Checkpointing
- **Dynamic highest-epoch checkpoint loading (Cell 11):**
  - *Original behavior:* `load_model_from_checkpoint()` hardcoded `torch.load('checkpoints/model_epoch_99.pt')` with no device mapping, no `weights_only`, and no missing-file guard.
  - *Modified behavior:* Added `load_model_from_checkpoint(checkpoint_path=None)` which globs `checkpoints/model_epoch_*.pt`, selects the highest epoch number via regex, raises a clear `FileNotFoundError` if none exist, and loads with `torch.load(checkpoint_path, map_location=device, weights_only=True)` onto `device` followed by `net.eval()`.
  - *Reason/impact:* Allows `train = False` to work after a 10-epoch run (`model_epoch_9.pt`) or any custom `epoch_count`, works cleanly across CPU/GPU devices, and avoids pickle security warnings.
- **Loss curve saving and safe fallback (Cell 13):**
  - *Original behavior:* Plotted `training_result["losses"]` without saving when `train = True`, and unconditionally loaded `images/loss-curve.png` (`height=600, width=600`) when `train = False`.
  - *Modified behavior:* When `train = True`, creates `images/` and saves `images/loss-curve.png`; when `train = False`, checks `os.path.exists("images/loss-curve.png")` (`height=1000, width=1000`) and prints a helpful message if absent.
  - *Reason/impact:* Persists the generated loss curve during local training and prevents `FileNotFoundError` when running `train = False` before `images/loss-curve.png` exists.
- **Training video generation and embedded playback (Cells 19–20):**
  - *Original behavior:* Only contained `Video("contrastive_Training_100.mp4", height=500)` relying on a pre-supplied video file, which raises `ValueError` in IPython without `embed=True`.
  - *Modified behavior:* Added Cell 19 to build `contrastive_Training_100.mp4` across all `checkpoints/model_epoch_*.pt` files by encoding `valLoader`, applying 2D `PCA`, and animating with `FuncAnimation(..., writer="ffmpeg", fps=2)`. Updated Cell 20 to `Video("contrastive_Training_100.mp4", height=500, embed=True)`.
  - *Reason/impact:* Eliminates dependency on a pre-recorded video asset and fixes the IPython `ValueError` during notebook display.

### Unchanged Areas
- **Dataset & Preprocessing:** `digit-recognizer/train.csv`, `val_count = 1000`, `default_transform`, and `MNISTDataset` remain unchanged.
- **Architecture & Loss Class:** `Network` (Cell 5) and the `ContrastiveLoss` class formula (Cell 6) remain unchanged; contrastive-loss training invocation and checkpoint loading are modified as noted in [Contrastive Loss Changes & Restoration Guide](docs/CONTRASTIVE_LOSS_CHANGES.md).
- **Vector Visualization:** `encoded_data` extraction, 3D `PCA` Plotly scatter, and 2D UMAP (`cosine` and Euclidean) remain unchanged.
- **Retrieval / RAG:** Not present in either the original Lesson 1 notebook or the modified notebook.

### Change Summary Table

| Area | Original | Modified | Impact |
|---|---|---|---|
| Setup & Imports | Classroom markdown + `tqdm.notebook` | Added `glob`, `re`; switched to `tqdm.tqdm` | Supports dynamic checkpoint sorting and works without `ipywidgets` |
| Data processing | `DataLoader` with `num_workers=2`, `prefetch_factor=100` | `num_workers=0`, `prefetch_factor` commented out | Fixes Python 3.14 `forkserver` `ValueError: too many fds` |
| Training | `train_model` created un-bound `Network()` on CPU using outer `optimizer` (`lr=0.005`) | Binds `optimizer` (`lr=1e-3`), `scheduler`, `loss_function` to `net.to(device)`; adds `net.train()` and `loss.item()` | Fixes parameter update bug, supports GPU, avoids graph retention |
| Epoch handling | Hardcoded `checkpoints/model_epoch_99.pt` | Dynamically loads max `model_epoch_*.pt` with `map_location` & `weights_only=True`; raises `FileNotFoundError` if empty | Works with local 10-epoch runs and requires `train = True` on first run |
| Loss Visualization | Unsaved plot; unguarded `Image("images/loss-curve.png")` | Saves `images/loss-curve.png` when `train=True`; checks existence when `train=False` | Persists loss plot and avoids crash when image is missing |
| Training Video | Pre-existing `contrastive_Training_100.mp4` without `embed=True` | Added Cell 19 (`FuncAnimation` + `ffmpeg` over checkpoints) and `embed=True` in Cell 20 | Generates video locally and fixes IPython `ValueError` |

---

## Important Configuration

| Setting / Variable | Location | Default Value | Purpose |
|---|---|---|---|
| `val_count` | Cell 2 | `1000` | Number of trailing rows reserved for validation (`41,000` train / `1,000` val) |
| `batch_size` | Cell 3 | `16` (train), `64` (val) | Mini-batch sizes for `trainLoader` and `valLoader` |
| `num_workers` | Cell 3 | `0` | Single-process loading to avoid Python 3.14 `forkserver` FD limit |
| `checkpoint_dir` | Cell 9 | `'checkpoints/'` | Directory where `model_epoch_{epoch}.pt` files are saved/loaded |
| `epoch_count`, `lr` | Cell 10 | `10`, `1e-3` | Number of epochs and `Adam` learning rate in active `train_model` |
| `train` | Cell 12 | `False` | `True` trains and saves checkpoints; `False` loads latest checkpoint |
| `pio.renderers.default` | Cell 1 | `'iframe'` | Renders Plotly 3D scatter plots via `iframe_figures/` HTML files |

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'torch'` (or other package):** Activate `.venv`, install all packages listed in [Installation](#installation), and select the `.venv` kernel in Jupyter/VS Code.
- **`ImportError: umap.plot requires pandas matplotlib datashader bokeh holoviews scikit-image and colorcet`:** Install `"umap-learn[plot]"` into `.venv`.
- **`ValueError: too many fds` in `DataLoader`:** Ensure `num_workers=0` (and `prefetch_factor` is removed/commented out) in Cell 3 when running on Python 3.14.
- **`FileNotFoundError: No checkpoints found in 'checkpoints/'`:** You ran with `train = False` before completing a first run. Set `train = True` in Cell 12 and run training first.
- **`ValueError: Mime type rendering requires nbformat>=4.2.0`:** Install `nbformat>=4.2.0` into `.venv` and **restart the kernel** (Plotly caches `nbformat = None` if imported before `nbformat` was installed).
- **`No saved loss curve at images/loss-curve.png`:** Expected when `train = False` if `train = True` has not been run yet with the updated Cell 13.
- **UMAP cell takes a long time:** `encoded_data` has `41,000` points and `random_state=42` forces UMAP single-threaded execution (`n_jobs=1`). Subsample (e.g., `encoded_data[:10000]`) or drop `random_state=42` and pass `n_jobs=-1` for faster plotting.
- **Training mode active during Cell 14 (`train = True`):** Note that `train_model` leaves `model` in `train()` mode (`Dropout`/`BatchNorm` active), whereas `load_model_from_checkpoint()` sets `net.eval()`. Call `model.eval()` before Cell 14 for deterministic embeddings after training.
- **Cell 19/20 video fails:** Ensure `ffmpeg` or `imageio-ffmpeg` is installed, `checkpoints/model_epoch_*.pt` exists, and `embed=True` is passed to `Video(...)`.
- **Cells run out of order (`NameError`):** Re-run sequentially from Cell 0.

---

## Project Structure

```text
multi-modal-rag/
├── MultiModal_Rag_Training.ipynb   # Modified notebook (training, checkpoints, PCA/UMAP, video)
├── README.md                       # Project documentation
├── docs/
│   └── CONTRASTIVE_LOSS_CHANGES.md # Contrastive loss differences & restoration guide
├── .gitignore                      # Ignores venv, caches, checkpoints, *.pt/*.pth, .env, logs
├── mnist_dataset.py                # Local helper (not tracked): MNISTDataset pair generator
├── digit-recognizer/               # Local dataset (not tracked): train.csv, test.csv, sample_submission.csv
├── checkpoints/                    # Generated (git-ignored): model_epoch_0.pt ... model_epoch_9.pt
├── iframe_figures/                 # Generated locally: Plotly iframe HTML outputs
└── contrastive_Training_100.mp4    # Generated locally by Cell 19
```
