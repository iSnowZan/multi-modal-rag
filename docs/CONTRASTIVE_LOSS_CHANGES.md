# Contrastive Loss Changes & Restoration Guide

## Overview

In [MultiModal_Rag_Training.ipynb](../MultiModal_Rag_Training.ipynb), contrastive learning trains a CNN encoder (`Network`) so that pairs of MNIST images from the same digit class have high cosine similarity (`1.0`) and pairs from different digit classes have low cosine similarity (`0.0`).

Comparing the current notebook against the original DeepLearning.AI course implementation:

- **Loss class definition (`Cell 6`, `class ContrastiveLoss`):** The mathematical formulation (`nn.CosineSimilarity(dim=-1, eps=1e-7)` followed by `nn.MSELoss()(score, distance)`) is **unchanged** from the course material.
- **Contrastive-loss training and orchestration (`Cell 10`, `train_model`, interacting with `Cell 8` and `Cells 11–12`):** The way `ContrastiveLoss` is instantiated, bound to the model/optimizer, trained across epochs, and loaded from checkpoints **has been modified**.
- **Reason for changes:** Moving `net` to `device`, binding `optimizer` to the trained `net`, calling `net.train()`, and accumulating `loss.item()` address device placement, parameter-binding, and tensor-accumulation issues visible in the commented-out original code in Cell 10. The exact reason for changing the default learning rate from `0.005` (Cell 8) to `1e-3` (Cell 10) cannot be verified from the notebook or Git history.

---

## Current Implementation

### Loss Definition (`Cell 6` — `class ContrastiveLoss(nn.Module)`)
- **Imports (`Cell 1`):** `import torch`, `from torch import nn, optim`, `from torch.utils.data import DataLoader`.
- **Class (`Cell 6`):**
  - `self.similarity = nn.CosineSimilarity(dim=-1, eps=1e-7)`
  - `forward(self, anchor, contrastive, distance)`:
    1. Computes `score = self.similarity(anchor, contrastive)` across the 64-dimensional embedding outputs of `Network`.
    2. Computes `nn.MSELoss()(score, distance)` using PyTorch's default `reduction='mean'`.
  - No margin or temperature hyperparameter is used.
- **Targets / Labels (`mnist_dataset.py` + `Cell 2`):**
  - `MNISTDataset.__getitem__` returns `(first, second, dis, label)` where `dis` is `1.0` for same-digit pairs and `0.0` for different-digit pairs.
  - Inside `train_model`, `distance` is cast via `distance.to(torch.float32).to(device)`.

### Contrastive-Loss Training Invocation (`Cell 10` — `def train_model(epoch_count=10, lr=1e-3):`)
- **Instantiation inside `train_model`:**
  - `net = Network().to(device)`
  - `optimizer = optim.Adam(net.parameters(), lr=lr)` (default `lr=1e-3`)
  - `scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.3)`
  - `loss_function = ContrastiveLoss()`
- **Training step & gradient flow:**
  - Calls `net.train()` at the start of each epoch (`Dropout(0.3)` and `BatchNorm2d` active).
  - Iterates over `trainLoader` (`batch_size=16`, `2,563` batches/epoch).
  - Calls `optimizer.zero_grad()`, runs `anchor_out = net(anchor.to(device))` and `contrastive_out = net(contrastive.to(device))`, computes `loss = loss_function(anchor_out, contrastive_out, distance)`, runs `loss.backward()`, steps `optimizer.step()`, and adds `loss.item()` to `epoch_loss`.
  - Steps `scheduler.step()` once per epoch and saves `checkpoints/model_epoch_{epoch}.pt`.
- **Note on `Cell 8`:** Module-level `optimizer` (`lr=0.005`), `loss_function = ContrastiveLoss()`, and `scheduler` are still executed in Cell 8 (bound to Cell 7's `net`), but `train_model` in Cell 10 shadows them with its local instances.

### Checkpoint Loading (`Cells 11–12`)
- `load_model_from_checkpoint(checkpoint_path=None)` dynamically loads the highest-numbered `checkpoints/model_epoch_*.pt` file (e.g., `checkpoints/model_epoch_9.pt` after a default 10-epoch run) using `map_location=device` and `weights_only=True`, then calls `net.eval()`.

---

## Original / Course Implementation

- **Loss Definition (`Contrastive Loss Function` section):**
  - Uses `ContrastiveLoss` with `nn.CosineSimilarity(dim=-1, eps=1e-7)` and `nn.MSELoss()(score, distance)` comparing similarity scores against ideal targets (`1` for positive pairs, `0` for negative pairs).
- **Training Configuration (`Define the Training Configuration` section / `Cell 8`):**
  - Defines module-level `optimizer = optim.Adam(net.parameters(), lr=0.005)`, `loss_function = ContrastiveLoss()`, and `scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.3)` attached to Cell 7's `net`.
- **Training Function (`Model Training` section / `Cell 10`, preserved commented out):**
  - Signature: `def train_model(epoch_count=10):`
  - Instantiates `net = Network()` locally without `.to(device)` and without `net.train()`.
  - Calls the module-level `optimizer`, `loss_function`, and `scheduler` from Cell 8 inside the epoch/batch loops.
  - Accumulates `epoch_loss += loss` (a PyTorch tensor) and converts with `epoch_loss.cpu().detach().numpy() / batches`.
- **Backup Checkpoint Loader (`Load from Backup` section / `Cell 11`):**
  - Hardcodes `torch.load('checkpoints/model_epoch_99.pt')` (a pre-trained 100-epoch checkpoint provided in the course environment).

---

## Cell-by-Cell Change Map

| Cell / Section | Identifier | Current Implementation | Original Implementation | Required Change to Restore |
|---|---|---|---|---|
| **Cell 6** (`ContrastiveLoss`) | `class ContrastiveLoss(nn.Module):` | `CosineSimilarity(dim=-1, eps=1e-7)` + `MSELoss()(score, distance)` | Identical `CosineSimilarity` + `MSELoss` implementation | **None** (already matches course formula) |
| **Cell 8** (Training config) | `optimizer = optim.Adam(net.parameters(), lr=0.005)` | Executed at module level, but shadowed inside `train_model` | Used directly by `train_model` (`lr=0.005`, global `loss_function`, `scheduler`) | **None** in Cell 8 itself (becomes active again if Cell 10 is reverted) |
| **Cell 10** (`train_model`) | `def train_model(epoch_count=10, lr=1e-3):` | Active local `train_model` with `net.to(device)`, local `Adam(lr=1e-3)`, `StepLR`, `ContrastiveLoss()`, `net.train()`, `loss.item()` | Commented-out `def train_model(epoch_count=10):` directly above it using global `optimizer`/`loss_function`/`scheduler` | Uncomment the original `train_model` block and remove/comment out the active `train_model(epoch_count=10, lr=1e-3)` |
| **Cell 11** (`load_model_from_checkpoint`) | `def load_model_from_checkpoint(checkpoint_path=None):` | Dynamic glob for highest `checkpoints/model_epoch_*.pt` with `map_location=device, weights_only=True` | Fixed load of `checkpoints/model_epoch_99.pt` | Restore fixed path `'checkpoints/model_epoch_99.pt'` (only if you provide a 100-epoch `model_epoch_99.pt` checkpoint) |
| **Cell 12** (`train` flag) | `train = False # set to True to run train the model` | Calls `train_model()` (10 epochs) or `load_model_from_checkpoint()` | Calls `train_model()` or loads `model_epoch_99.pt` | Set `train = True` (and pass `epoch_count=100` if reproducing 100-epoch training) or supply `model_epoch_99.pt` |

---

## Exact Changes Required to Restore Original Implementation

### Step 1 — Verify `Cell 6` (`class ContrastiveLoss`)
- **Where to go:** Cell 6 (`class ContrastiveLoss(nn.Module):`).
- **What currently exists:** `CosineSimilarity(dim=-1, eps=1e-7)` followed by `nn.MSELoss()(score, distance)`.
- **What needs to change:** No change required; this cell already matches the original course implementation.

### Step 2 — Restore `train_model` in `Cell 10`
- **Where to go:** Cell 10 (contains the commented-out original `train_model` followed by `def train_model(epoch_count=10, lr=1e-3):`).
- **What currently exists:** The original `train_model(epoch_count=10)` is commented out (`# def train_model(epoch_count=10):# ...`), and the active `train_model(epoch_count=10, lr=1e-3)` binds its own `Network().to(device)`, `Adam(lr=1e-3)`, `StepLR`, and `ContrastiveLoss()`.
- **What needs to change:**
  1. Remove or comment out `def train_model(epoch_count=10, lr=1e-3):` and its body.
  2. Uncomment the original `# def train_model(epoch_count=10):#` block directly above it so `train_model` uses Cell 8's `optimizer` (`lr=0.005`), `loss_function = ContrastiveLoss()`, and `scheduler`.
- **Important caveat verified from the code:** In the original commented-out `train_model`, `net = Network()` creates a new local model instance while `optimizer` in Cell 8 remains bound to Cell 7's `net` (and local `net` is not moved to `device`). On CPU (`device = 'cpu'`), forward passes run on the local `net` while `optimizer.step()` updates Cell 7's `net`; on CUDA, `anchor.to(device)` and CPU `net` will raise a device-mismatch error. If you want the course's `lr=0.005` while still actually updating the trained `net`, keep the active `train_model` structure and pass `train_model(lr=0.005)` instead.

### Step 3 — Optional: Restore 100-Epoch Checkpoint Path in `Cell 11` (`load_model_from_checkpoint`)
- **Where to go:** Cell 11 (`def load_model_from_checkpoint(checkpoint_path=None):`).
- **What currently exists:** Dynamic lookup of the highest `checkpoints/model_epoch_*.pt`.
- **What needs to change:** If you specifically want the original course behavior expecting `checkpoints/model_epoch_99.pt`, replace Cell 11 with a load of `'checkpoints/model_epoch_99.pt'` (requires either placing a 100-epoch `model_epoch_99.pt` file in `checkpoints/` or first running `train_model(epoch_count=100)`).

---

## Dependency / Import Changes

> No additional dependency or import changes are required.

`ContrastiveLoss` and `train_model` use only `torch`, `torch.nn`, `torch.optim`, `os`, and `tqdm`, all of which are already imported in the notebook.

---

## Training Loop Changes

Restoring the original `train_model` in **Cell 10** directly changes the training loop behavior:

- **Loss initialization:** Moves from local `loss_function = ContrastiveLoss()` inside `train_model` back to Cell 8's module-level `loss_function`.
- **Optimizer & learning rate:** Changes from local `Adam(net.parameters(), lr=1e-3)` back to Cell 8's `Adam(..., lr=0.005)` (bound to Cell 7's `net`).
- **Model mode & device:** Removes `net.train()` and `.to(device)` inside `train_model`.
- **Loss accumulation:** Changes from scalar `epoch_loss += loss.item()` back to tensor `epoch_loss += loss` converted via `epoch_loss.cpu().detach().numpy() / batches`.
- **Input tensors, target labels, batch structure (`anchor, contrastive, distance, label`), and `loss.backward()` / `optimizer.step()` / `scheduler.step()` order:** Unchanged.

---

## Epoch / First-Run Interaction

Restoring the original contrastive-loss training setup affects existing checkpoints and the `train` flag (see [README.md](../README.md#running-the-notebook-first-run--epoch-requirement) for the base first-run rules):

- **Does the model need to be retrained?** **Yes.** Existing `checkpoints/model_epoch_0.pt`..`model_epoch_9.pt` weights were trained using the modified `train_model(epoch_count=10, lr=1e-3)`.
- **Should `train` be set back to `True`?** **Yes.** To produce weights from the restored training loop, set `train = True` in Cell 12 (and use `epoch_count=100` if you want `model_epoch_99.pt`).
- **Do existing generated artifacts become invalid for comparing runs?** **Yes.** After changing the training/loss setup, existing `checkpoints/model_epoch_*.pt`, `images/loss-curve.png`, `contrastive_Training_100.mp4`, and `encoded_data` embeddings reflect the previous training configuration and should be regenerated before comparing results.
- **Can you simply set `train = False`?** Only if you already have a valid checkpoint matching the configuration you intend to evaluate (for example, `checkpoints/model_epoch_99.pt` if you also restored Cell 11's hardcoded path).

---

## Before / After Flow

```text
CURRENT (Modified Training Loop)

trainLoader batch (anchor, contrastive, distance)
  ↓
Cell 10: net = Network().to(device) [net.train()]
  ↓
Cell 6/10: loss_function = ContrastiveLoss() (local)
           Adam(net.parameters(), lr=1e-3) + StepLR
  ↓
Backpropagation (updates local net weights)
  ↓
checkpoints/model_epoch_0.pt ... model_epoch_9.pt
```

versus:

```text
ORIGINAL / COURSE (Commented-Out Training Loop)

trainLoader batch (anchor, contrastive, distance)
  ↓
Cell 10: net = Network() [CPU only, no net.train()]
  ↓
Cell 6/8: loss_function = ContrastiveLoss() (global)
          Adam(Cell-7-net.parameters(), lr=0.005) + StepLR
  ↓
Backpropagation (optimizer steps Cell 7 net, not local net)
  ↓
checkpoints/model_epoch_{epoch}.pt (or pre-trained model_epoch_99.pt)
```

---

## If You Want to Reproduce the Course Implementation

1. Open [MultiModal_Rag_Training.ipynb](../MultiModal_Rag_Training.ipynb).
2. Confirm **Cell 6** (`ContrastiveLoss`) already matches the course loss definition.
3. In **Cell 10**, uncomment the original `train_model(epoch_count=10)` block and remove/comment out `train_model(epoch_count=10, lr=1e-3)` (or pass `lr=0.005` to the active `train_model` if you want the course learning rate without reintroducing the Cell 7 vs. Cell 10 `net` mismatch).
4. Verify no extra imports are needed (already satisfied).
5. In **Cell 11**, optionally restore `checkpoints/model_epoch_99.pt` if supplying or training a 100-epoch checkpoint.
6. Set `train = True` in **Cell 12** (or provide `checkpoints/model_epoch_99.pt` with `train = False`).
7. Re-run training from Cell 0 through Cell 12 to regenerate checkpoints.
8. Re-run Cells 13–20 to regenerate `images/loss-curve.png`, `encoded_data`, PCA/UMAP plots, and `contrastive_Training_100.mp4`.
9. Verify the resulting loss curve and embedding plots against the course lesson video.

---

## If You Want to Keep the Current Implementation

No restoration changes are required. Keep Cell 10's active `train_model(epoch_count=10, lr=1e-3)` and Cell 11's dynamic checkpoint loader, and follow the standard First Run (`train = True`) and Subsequent Runs (`train = False`) instructions in [README.md](../README.md). Note that embeddings and loss values will reflect 10-epoch training at `lr=1e-3` (with `net.train()` and active weight updates on `device`) rather than the course's pre-trained 100-epoch `model_epoch_99.pt` checkpoint.

---

## Design Notes: Classic Contrastive Loss vs. Cell 6's Course Formulation

Independently of the `train_model` differences in Cell 10, note that **`ContrastiveLoss` in Cell 6 (inherited from the course) does not follow the classic contrastive loss formulation** (Hadsell, Chopra & LeCun, 2006) or modern multi-modal contrastive losses (InfoNCE / NT-Xent / CLIP):

- **No margin term (classic Siamese contrastive loss):** Classic contrastive loss penalizes Euclidean distance $d = \|f(x_1) - f(x_2)\|_2$ for same-class pairs and applies a hinge margin $\max(0, m - d)^2$ for different-class pairs so negatives stop incurring loss once separated beyond $m$. Instead, Cell 6 computes `CosineSimilarity` in $[-1, 1]$ and applies `MSELoss` toward `1.0` (positive) or `0.0` (negative), which pulls negative pairs toward exact orthogonality (`0.0`) and penalizes negative cosine similarities (`< 0.0`) back toward `0.0`.
- **Single-pair sampling without temperature or in-batch negatives:** `MNISTDataset` pairs each anchor with a single random positive or negative sample at dataset creation time, rather than computing temperature-scaled softmax cross-entropy across all in-batch negatives (as in InfoNCE / CLIP).
- **Unconstrained embedding norms:** `CosineSimilarity` normalizes vectors internally, leaving L2 embedding magnitudes unconstrained during training—even though Cell 18 runs UMAP with the default Euclidean metric (`umap.UMAP(random_state=42)`), which is sensitive to vector norms.
- **Target naming:** `MNISTDataset` sets `dis = 1.0` for same-digit pairs and `0.0` for different-digit pairs, so the `distance` argument in `ContrastiveLoss.forward` acts as a similarity target rather than a distance.

---

## Verification Checklist

- [x] Original contrastive-loss implementation identified (`Cell 6` loss formula + commented-out `Cell 10` `train_model` + `Cell 8` config + `Cell 11` `model_epoch_99.pt`)
- [x] Current contrastive-loss implementation identified (`Cell 6` loss formula + active `Cell 10` `train_model(epoch_count=10, lr=1e-3)` + `Cell 11` dynamic checkpoint loader)
- [x] Relevant notebook cells identified (`Cells 6, 8, 10, 11, 12`)
- [x] Required imports identified (none required beyond existing imports)
- [x] Training-loop changes identified (`Cell 10` instantiation, `lr`, `net.train()`, `.to(device)`, `loss.item()`)
- [x] Required parameter changes identified (`lr=1e-3` vs `0.005`; `epoch_count=10` vs 100-epoch `model_epoch_99.pt`)
- [x] Retraining requirement identified
- [x] Artifact regeneration requirement identified (`checkpoints/`, `images/loss-curve.png`, `contrastive_Training_100.mp4`, `encoded_data`)
- [x] First-run epoch behavior documented
- [x] README links to this document
