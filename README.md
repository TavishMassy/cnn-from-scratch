# cnn-from-scratch

Pure-NumPy Convolutional Neural Network implementing manual forward passes, explicit spatial chain-rule backpropagation, and SGD optimization for MNIST digit classification without PyTorch or TensorFlow.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)

![High-confidence correct MNIST predictions from main.ipynb](docs/assets/mnist-high-conf-corrects.png)
*Sample high-confidence correct predictions (`Conf > 0.90`) from the `main.ipynb` evaluation run.*

Also viewable on Kaggle: [cnn-from-scratch](https://www.kaggle.com/code/tavishmassy/cnn-from-scratch)

## Quickstart

```bash
git clone https://github.com/TavishMassy/cnn-from-scratch.git
cd cnn-from-scratch
python -m pip install numpy scikit-learn matplotlib scikit-image jupyter
```

Open and run either notebook:

- `main.ipynb` — modular runner importing layers from `src/module.py` and activations from `src/functions.py` (500 train / 100 test MNIST subset).
- `cnn-from-scratch.ipynb` — self-contained walkthrough with LaTeX derivations for `Linear`, `Conv2d`, and `MaxPool2d` (2,500 train / 500 test MNIST subset).

## System Architecture

```mermaid
flowchart TD
    inputImg["MNIST Image (1 x 28 x 28)"] --> convLayer["Conv2d (1 -> 8 ch, 3x3, pad=1)"]
    convLayer --> reluAct["ReLU Activation"]
    reluAct --> poolLayer["MaxPool2d (2x2, stride=2)"]
    poolLayer --> flatLayer["Flatten (8 x 14 x 14 -> 1568)"]
    flatLayer --> fcLayer["Linear (1568 -> 10)"]
    fcLayer --> softmaxOut["F.Softmax (10 probabilities)"]
    softmaxOut --> ceLoss["CrossEntropyLoss (eps=1e-9)"]
```
*Forward data flow and tensor shapes through `MNIST_CNN`, matching `main.ipynb` and `cnn-from-scratch.ipynb`.*

## Core Training Loop

```mermaid
sequenceDiagram
    participant T as Training Loop
    participant M as MNIST_CNN
    participant L as CrossEntropyLoss
    participant O as SGD lr=0.01
    T->>M: forward pass with image
    M-->>T: probability vector of length 10
    T->>L: compute loss against one-hot label
    L-->>T: scalar loss
    L-->>T: backward returns pred - target
    T->>M: reverse-order layer backward pass
    T->>O: step updates weights and biases
    T->>O: zero_grad clears buffers
```
*Per-sample SGD step executing explicit forward and reverse-order backward passes without an autograd engine.*

## Key Engineering Features & Guardrails

- **Numerical Stability in Softmax & Cross-Entropy:** `Functional.Softmax` shifts logits by the row max before exponentiating to avoid overflow; `CrossEntropyLoss.forward` adds `epsilon = 1e-9` inside `np.log` to prevent `log(0)` NaNs (`src/functions.py`, `src/module.py`).
- **Combined Softmax + Cross-Entropy Gradient:** `CrossEntropyLoss.backward` returns `self.predictions - self.targets` directly, simplifying the output layer gradient instead of computing a full Softmax Jacobian (`src/module.py`).
- **Explicit Spatial Backpropagation & Padding Cleanup:** `Conv2d.backward` accumulates gradients across sliding windows on the padded input and strips padding borders before propagating `d_inputs` upstream (`src/module.py`).
- **Deterministic Max-Pool Gradient Routing:** `MaxPool2d.backward` builds a boolean mask locating the max value in each window so gradients flow only to winning activations (`src/module.py`).
- **Train/Eval Mode Switching:** `Module` exposes `train()` and `eval()` flags used by `Dropout` (inverted dropout scaling by `1 / (1 - p)` during training, identity pass during evaluation) (`src/module.py`).

## Benchmarks / Evaluation Results

Measured on local CPU with Python 3.12, per-sample `SGD` (`lr=0.01`), for 5 epochs on `mnist_784` subsets.

| Notebook Run | Train / Test Split | Epoch 1 Loss / Train Acc | Epoch 5 Loss / Train Acc |
|---|---|---:|---:|
| `main.ipynb` (Cell 4) | 500 / 100 | 2.2764 / 16.80% | 0.2697 / 90.40% |
| `cnn-from-scratch.ipynb` (Cell 10) | 2,500 / 500 | 0.8506 / 72.68% | 0.2672 / 92.32% |

### Sample Evaluation Visuals

![High-confidence misclassifications on the MNIST test subset](docs/assets/mnist-high-conf-errors.png)
*High-confidence errors (`Conf > 0.50`) on the 100-image test split (`main.ipynb`, Cell 5).*

## Key Engineering Decisions & Trade-Offs

- **Explicit Nested Loops in `Conv2d` / `MaxPool2d` Over `im2col`:** Nested Python loops mirror the textbook sliding-window definition directly, making the forward pass and spatial chain rule easy to audit line-by-line at the cost of slower CPU throughput.
- **Per-Sample Online SGD Over Mini-Batching:** Updating weights after every single image keeps tensor shapes 3D `(C, H, W)` without an extra batch dimension, simplifying layer code at the expense of noisier gradient steps and no vectorized batch parallelism.
- **Pure-NumPy Module API Over Autograd:** Mirroring PyTorch's `Module` / `Functional` (`F`) / `SGD` naming makes the transition to production frameworks intuitive while exposing every intermediate cache (`self.inputs`, `self.padded_input`, `self.mask`) explicitly.
- **Small Gaussian Weight Init (`* 0.01`):** `NuralMaths.neuralNet` scales random normal weights by `0.01` for initial stability; deeper networks would benefit from He/Xavier initialization to avoid vanishing gradients.

## Known Limitations

> [!WARNING]
> - **No Vectorized Mini-Batching or GPU Support:** `Conv2d` and `MaxPool2d` iterate with nested Python loops over single `(C, H, W)` samples, so training on the full 60,000-image MNIST dataset would be prohibitively slow on CPU.
> - **Missing Test-Set Accuracy Scalar:** The evaluation cells display qualitative high-confidence correct and error digit plots, but do not compute or print an aggregate test-set accuracy percentage.
> - **No Automated Test Suite or Dependency Manifest:** There is no `requirements.txt`, `pyproject.toml`, `tests/` directory, or CI workflow in this repository; `main.ipynb` also imports `skimage` without using it.
> - **Tied-Max Double Counting in `MaxPool2d.backward`:** The boolean mask `(image_chunk == max_val)` routes the full upstream gradient to every pixel tied for the maximum in a window rather than splitting it or choosing one index.

## Repository Structure

```text
cnn-from-scratch/
├── docs/
│   └── assets/
│       ├── mnist-high-conf-corrects.png
│       └── mnist-high-conf-errors.png
├── src/
│   ├── functions.py          # Functional (F) alias: ReLU, Sigmoid, Tanh, Softmax
│   └── module.py             # NuralMaths, Module, Linear, Conv2d, MaxPool2d, Flatten, Dropout, CrossEntropyLoss, SGD
├── cnn-from-scratch.ipynb    # Self-contained walkthrough with LaTeX derivations (2,500 train / 500 test)
├── main.ipynb                # Modular MNIST runner importing from src/ (500 train / 100 test)
└── README.md
```

## Verification / Running Tests

No automated `pytest` suite, linter config, or CI workflow is currently included in this repository. To verify changes manually:

1. Run `main.ipynb` top-to-bottom and confirm Epoch 1–5 training loss decreases and evaluation plots render without error.
2. Quick import smoke check for the `src/` package:

```bash
python -c "import sys; sys.path.append('./src'); import module, functions; print('Imports OK')"
```
