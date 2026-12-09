# Why does a good model make confident mistakes? Fashion-MNIST · Team Kangaroos

Course project for **AI and Visualization (UE)**. We take a ResNet-18 that classifies Fashion-MNIST at 94.5 % accuracy and use visualisation to understand the remaining errors: which classes get confused, why many errors come with high confidence, and what in the images and in the network drives them.

The project runs in two phases. In each phase one pair works with generative AI (AI-aided) and the other pair works without it (human-only). The pairs swap roles between phases, so we can compare both ways of working on the same question.

| Phase | Access to the model | AI-aided pair | Human-only pair |
|---|---|---|---|
| **Phase 1** | Black box: only images in, class probabilities out | Maximilian & Fabian | Angelina & Adina |
| **Phase 2** | White box: activations, gradients and weights | Angelina & Adina | Maximilian & Fabian |

---

## Contents

- [Dataset](#dataset)
- [The shared model](#the-shared-model)
- [Key term: camouflaged errors](#key-term-camouflaged-errors)
- [Phase 1 · Black-box analysis](#phase-1--black-box-analysis)
- [Phase 2 · Inside the model](#phase-2--inside-the-model)
- [Limitations](#limitations)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Documentation of AI use](#documentation-of-ai-use)
- [Team](#team)

---

## Dataset

[**Fashion-MNIST**](https://github.com/zalandoresearch/fashion-mnist) ([Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist)): 70,000 grayscale images (28 × 28 px) of clothing, 60,000 for training and 10,000 for testing.

| 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| T-shirt/top | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |

The notebooks download the data with `torchvision.datasets.FashionMNIST` into a local `data/` folder (not committed).

## The shared model

All Phase 2 work uses **one** model, stored in [`shared_model/`](shared_model/). It is the model behind the Phase 1 key visualisation.

| | |
|---|---|
| Architecture | ResNet-18 from [kefth/fashion-mnist](https://github.com/kefth/fashion-mnist): 1-channel input, 3 residual stages (64/128/256 channels), average pooling to 256 features, linear layer to 10 classes |
| Training | 15 epochs, seed 42, batch 128, AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, random horizontal flip + 2-px padded random crop |
| Input normalisation | pixels in [0, 1], then `(x - 0.2860) / 0.3530` |
| Test accuracy | **94.53 %**, 547 errors (GPU) · 94.52 %, 548 errors (CPU) |

| File | Content |
|---|---|
| [`kefth_resnet18_fmnist_e15_s42.pth`](shared_model/kefth_resnet18_fmnist_e15_s42.pth) | trained weights (`state_dict`) |
| [`phase1_predictions.csv`](shared_model/phase1_predictions.csv) | all 10,000 test images: true and predicted class, confidence, runner-up, margin, all 10 probabilities, `camouflaged` flag |
| [`export_phase1_predictions.py`](shared_model/export_phase1_predictions.py) | rebuilds the CSV from the weights (model class included) |

> **Use the normalisation above** (`Normalize((0.2860,), (0.3530,))`, not `(0.5,), (0.5,)`). With the wrong values the model still runs, but the predictions are off.
>
> **Sanity check:** a correctly loaded shared model gives 94.53 % accuracy and 547 errors. Different numbers mean a different checkpoint or different preprocessing.

Loading instructions and the full CSV column list are in [`shared_model/README.md`](shared_model/README.md).

## Key term: camouflaged errors

A **camouflaged error** is a misclassified test image that looks like a normal, correct prediction from the outside: at least 8 of its 10 nearest neighbours in the output space (log-probabilities) are *correct* predictions of the class the model chose. Such errors cannot be spotted by looking for unusual outputs.

With the shared model, **143 of the 547 errors (26.1 %)** are camouflaged, with a median confidence of 95.2 %. The share depends on k and the threshold (14–36 % across 9 settings). The `camouflaged` column of `phase1_predictions.csv` holds the reference flag.

---

## Phase 1 · Black-box analysis

**Question:** how does the model behave, and where and how does it fail, when we only see its inputs and outputs?

| Notebook / folder | Pair | What it contains |
|---|---|---|
| [`InitialModelAndVis.ipynb`](Phase%201/GroupMaxFabian%20-%20AI%20aided/InitialModelAndVis.ipynb) | AI-aided (Maximilian) | Starter notebook: data loading, ResNet-18 training, first black-box plots |
| [`Phase1_BlackBox_Visualizations.ipynb`](Phase%201/GroupMaxFabian%20-%20AI%20aided/Phase1_BlackBox_Visualizations.ipynb) | AI-aided (Fabian) | Trains the shared model and builds 31 black-box views in 8 families: errors, confidence, output space, input space, image attributes, training data, perturbations/occlusion/morphing, training dynamics. The model is only reached through `predict_proba` |
| [`interactiveVisualizer.ipynb`](Phase%201/GroupMaxFabian%20-%20AI%20aided/interactiveVisualizer.ipynb) | AI-aided (Maximilian) | Interactive "What-If" stress tester and occlusion canvas (ipywidgets) |
| [`phase1_followup/`](Phase%201/GroupMaxFabian%20-%20AI%20aided/phase1_followup/) | AI-aided (Fabian) | Rework after the midpoint feedback: robustness of the camouflaged-error definition, occlusion baselines, scripts and PNGs for the revised slides |
| [`Vis4AI.ipynb`](Phase%201/GroupAngelinaAdina%20-%20human/Vis4AI.ipynb) | Human-only (Angelina & Adina) | Own training run (horizontal/vertical flips, rotation, translation; 92.10 %), confusion matrix, PCA and t-SNE of the pooled activations, confidence vs. correctness, reliability diagram with ECE, high-confidence errors |
| [`Key_Visualisation_Phase1_Team_Kangaroos.pdf`](Phase%201/Key_Visualisation_Phase1_Team_Kangaroos.pdf) | Team | Phase 1 key visualisation |

**Main findings (shared model):**
- Errors stay within two blocks of similar items: tops (T-shirt/top, Shirt, Pullover, Coat) and footwear (Sandal, Sneaker, Ankle boot). **95.8 %** of all errors fall inside these blocks.
- Many errors are confident: **118 of 547 errors (21.6 %)** have a confidence of at least 90 %.
- Camouflaged errors resemble *training* images of the predicted class more often than other errors do (62 % vs. 44 %, p = 3 × 10⁻⁴, stable across all 9 definitions).
- Confidence alone still separates camouflaged errors from correct predictions fairly well (AUROC 0.84).
- The human-only pair's separately trained model (92.10 %) shows the same confused class blocks, so these patterns hold across training runs.

## Phase 2 · Inside the model

**Question:** why does the model make *confident* errors? How do camouflaged errors differ from ordinary boundary errors and from correct predictions inside the network?

*Work in progress.*

| Notebook | Pair | Methods |
|---|---|---|
| [`Phase2_Visualisations.ipynb`](Phase%202/GroupMaxFabian%20-%20human/Phase2_Visualisations.ipynb) | Human-only (Fabian) | Nearest training neighbours in the 256-d feature space; neighbour count vs. confidence as an error detector (AUROC); Integrated Gradients with a completeness check; average saliency per confusion pair; deletion test against random pixels |
| [`Max_GradCAM.ipynb`](Phase%202/GroupMaxFabian%20-%20human/Max_GradCAM.ipynb) | Human-only (Maximilian) | Grad-CAM (Captum, last block of layer 3, 7 × 7) on the most confident misclassified Shirts |
| [`AIxVis_phase_2 - Adina.ipynb`](Phase%202/GroupAngelinaAdina%20-%20AI%20aided/AIxVis_phase_2%20-%20Adina.ipynb) | AI-aided (Adina) | Layer-by-layer nearest-neighbour trajectories (layers 1–3, cosine, k = 15); class-selective channels; logit decomposition; layer-3 feature maps |
| [`phase2_additions_merged - Angelina.ipynb`](Phase%202/GroupAngelinaAdina%20-%20AI%20aided/phase2_additions_merged%20-%20Angelina.ipynb) | AI-aided (Angelina) | Class-selective channels; decision direction per group; channel ablation with a random-channel control; necessity vs. sufficiency; linear probes per depth; training-image influence; counterfactual edit size; training-label audit |

## Limitations

- **One model, one seed.** All shared numbers come from a single training run (seed 42). In Phase 1 the hardest classes were the same over 3 seeds; the other findings were not repeated on other seeds.
- **The camouflaged definition is a parameter choice.** k = 10 neighbours and a threshold of 8 of 10 are our choice. Across 9 settings the share of camouflaged errors ranges from 14 % to 36 %. The training-neighbour finding holds for all 9. Single borderline images can flip between runs: image #6159 sits exactly on the threshold, which is why some runs report 142 camouflaged errors instead of 143.
- **Small groups.** 143 camouflaged errors split over many class pairs leave only about 15 images for each of the most frequent pairs (e.g. Shirt → Pullover). Per-pair results are therefore uncertain.
- **Two different models in Phase 1.** The human-only pair trained its own model (different augmentation and normalisation, 92.10 %). Phase 1 numbers of the two pairs come from different models and can only be compared as patterns, not as exact values.
- **Correlation, not causation.** Training-neighbour similarity, training-image influence and the label audit show associations. Whether mislabelled or ambiguous training images *cause* the errors would require relabelling or removing them and retraining. Channel ablations are causal only for the last layer, because they edit the pooled 256-d features.
- **Approximations in Phase 2.** Channel selectivity is computed on the test set, the same data the effects are measured on; a training-set version would be cleaner. Training-image influence uses only the last layer and the final checkpoint.
- **Limits of the attribution methods.** Integrated Gradients uses a black baseline, which equals the image background: pixels that are black get zero attribution by construction, even inside a dark garment. Grad-CAM on layer 3 has a resolution of only 7 × 7, upsampled to 28 × 28.
- **Low-resolution data.** Fashion-MNIST images are 28 × 28 grayscale, centred and isolated. Fine details such as buttons or collars are barely visible, and findings may not carry over to real product photos.

---

## Repository structure

```
AIANDVIS/
├── README.md
├── team-info.json                         team members
├── workload.json                          workload split
├── shared_model/                          the one model all Phase 2 work uses (see above)
├── Final Presentation.txt                 link to presentation and slides on Google Drive
├── Phase 1/
│   ├── Key_Visualisation_Phase1_Team_Kangaroos.pdf
│   ├── ai_reflection_midpoint.md          GenAI reflection, Phase 1
│   ├── GroupMaxFabian - AI aided/
│   │   ├── InitialModelAndVis.ipynb
│   │   ├── Phase1_BlackBox_Visualizations.ipynb
│   │   ├── interactiveVisualizer.ipynb
│   │   ├── phase1_followup/               follow-up scripts, numbers and slide PNGs
│   │   └── ai-interactions/               prompt logs and individual reflections
│   └── GroupAngelinaAdina - human/
│       └── Vis4AI.ipynb
└── Phase 2/
    ├── AI and Visualisation - Team Kangaroos - Final Presentation.pdf
    ├── GroupMaxFabian - human/
    │   ├── Phase2_Visualisations.ipynb
    │   └── Max_GradCAM.ipynb
    └── GroupAngelinaAdina - AI aided/
        ├── ai-interactions/               prompt logs and individual reflections
        ├── AIxVis_phase_2 - Adina.ipynb
        └── phase2_additions_merged - Angelina.ipynb
```

Downloaded data (`data/`) and computed caches (`cache/`) stay local and are not committed.

## Getting started

```bash
git clone https://github.com/KrausMax/AIANDVIS.git
cd AIANDVIS
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn scipy captum opencv-python ipywidgets
```

`umap-learn` is optional (Phase 1 uses t-SNE without it). A GPU helps for training and for the gradient-based Phase 2 methods, but everything runs on CPU.

**Work with the predictions only (no model needed):**

```python
import pandas as pd

df = pd.read_csv("shared_model/phase1_predictions.csv")
errors = df[~df.is_correct]
camouflaged = df[df.camouflaged]
print(f"{len(errors)} errors, {len(camouflaged)} camouflaged")   # 547 errors, 143 camouflaged
```

**Load the model:** see [`shared_model/README.md`](shared_model/README.md). Notebooks in `Phase 2/…/` reach the weights at `../../shared_model/kefth_resnet18_fmnist_e15_s42.pth`. In Google Colab, upload the `.pth` file first. The Colab notebooks clone [kefth/fashion-mnist](https://github.com/kefth/fashion-mnist) for its `model.py`.

**Rebuild the predictions CSV:**

```bash
python shared_model/export_phase1_predictions.py
```

## Documentation of AI use

The AI-aided pair records how it uses generative AI (prompts, decisions, corrections) and reflects on it.

- **Phase 1** (Maximilian & Fabian, Claude Code): prompt logs and individual reflections in [`Phase 1/GroupMaxFabian - AI aided/ai-interactions/`](Phase%201/GroupMaxFabian%20-%20AI%20aided/ai-interactions/). The joint reflection, including a comparison with the human-only pair, is in [`Phase 1/ai_reflection_midpoint.md`](Phase%201/ai_reflection_midpoint.md).
- **Phase 2** (Angelina & Adina): logs and reflection in [`Phase 2/GroupAngelinaAdina - AI aided/ai_interactions`](Phase%202/GroupAngelinaAdina%20-%20AI%20aided/ai_interactions) .

## Team

| Name | GitHub | Phase 1 | Phase 2 |
|---|---|---|---|
| Maximilian Kraus | [@KrausMax](https://github.com/KrausMax) | AI-aided | Human-only |
| Fabian Spanring | [@fabianspan](https://github.com/fabianspan) | AI-aided | Human-only |
| Angelina Das | [@angelinaa7](https://github.com/angelinaa7) | Human-only | AI-aided |
| Adina Bulai | [@abisrandom](https://github.com/abisrandom) | Human-only | AI-aided |

The workload is split equally (25 % each; see [`workload.json`](workload.json)).

