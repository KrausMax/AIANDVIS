# Shared model (Phase 1 → Phase 2)

The one model the whole team uses. It is the model behind the Phase 1 key visualisation and talk track.

| File | What it is |
|---|---|
| `kefth_resnet18_fmnist_e15_s42.pth` | Trained weights (`state_dict`). Same bytes as the Phase 1 `cache/kefth_resnet18_fmnist_e15_s42.pt`; `.pt` and `.pth` are the same format |
| `phase1_predictions.csv` | All 10,000 test images: truth, prediction, confidence, all 10 probabilities, camouflaged flag |
| `export_phase1_predictions.py` | Rebuilds the CSV from the weights (model class included, no kefth clone needed) |

## The model

| | |
|---|---|
| Architecture | ResNet18 from [kefth/fashion-mnist](https://github.com/kefth/fashion-mnist), `model.resnet18()`: 3 residual stages (64/128/256), 1-channel `conv1`, `avgpool` → 256 features → `fc` (10) |
| Training | 15 epochs, seed 42, batch 128, AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, random horizontal flip + 2-px padded random crop |
| **Input** | **raw pixels `x` in [0, 1], then `(x - 0.2860) / 0.3530`** |
| Test accuracy | **94.53 %**, 547 errors (GPU). A CPU run gives 94.52 %, 548 errors |
| Camouflaged errors | **143 of 547 (26.1 %)**, median confidence 95.2 % |

> ⚠️ **Normalisation:** the Phase 1 notebook in `GroupAngelinaAdina` uses `transforms.Normalize((0.5,), (0.5,))`. With these weights you must use `transforms.Normalize((0.2860,), (0.3530,))`. With the wrong normalisation the model still runs, but every prediction is off.

## Loading it

With kefth's `model.py` (as in `Vis4AI.ipynb`), the state_dict keys match directly:

```python
import torch, torch.nn as nn
from torchvision import transforms
import model                                   # kefth/fashion-mnist

net = model.resnet18()
net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)  # already 1-channel, harmless
net.load_state_dict(torch.load("kefth_resnet18_fmnist_e15_s42.pth", map_location="cpu"))
net.eval()

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),   # NOT (0.5,), (0.5,)
])
```

Without the kefth clone, use the class in the export script:

```python
from export_phase1_predictions import load_model, predict_proba
net = load_model("shared_model/kefth_resnet18_fmnist_e15_s42.pth")
probs = predict_proba(net, X, device="cpu")   # X: raw images in [0, 1], shape (N, 28, 28)
```

## The CSV

One row per test image, in the official Fashion-MNIST test-set order (`torchvision.datasets.FashionMNIST(train=False)`, no shuffling). The first five columns are the same as in the Phase 1 `phase1_model_predictions.csv`, so code written for that file reads this one unchanged.

| Column | Meaning |
|---|---|
| `image_idx` | index in the test set (0–9999) |
| `true_label`, `pred_label` | class names (`T-shirt/top`, `Trouser`, …, `Ankle boot`) |
| `is_correct` | prediction == truth |
| `max_confidence` | probability of the predicted class |
| `true_idx`, `pred_idx` | class indices 0–9 |
| `second_label`, `second_confidence` | runner-up class and its probability |
| `margin` | `max_confidence - second_confidence` |
| `camouflaged` | Phase 1 definition: an error where ≥ 8 of its 10 nearest neighbours in the output space (log-probabilities) are correct predictions of the predicted class |
| `camouflage_share` | that neighbour share (0–1); empty for correct predictions |
| `prob_T-shirt` … `prob_Ankle_boot` | all 10 softmax probabilities |

The four Phase 1 example images #2985, #5672, #5806 and #68 are all errors with `camouflaged = True`.

**142 or 143?** `Phase2_Visualisations.ipynb` reports 142 camouflaged errors, this CSV and the Phase 1 slides report 143. The only image that differs is **#6159** (Shirt → T-shirt, 63 % confidence). It sits exactly on the threshold (8 vs 7 of 10 neighbours), and tiny GPU rounding differences flip it. Predictions, accuracy and the 547 errors are identical.

## Rebuilding the CSV

```
python shared_model/export_phase1_predictions.py            # downloads Fashion-MNIST to shared_model/data if needed
python shared_model/export_phase1_predictions.py --data <folder with FashionMNIST/> --cpu
```
