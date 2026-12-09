# AI Interaction Log - Phase I (Max)

This log tracks my AI interactions and reflections during Phase I (Black-Box Error Analysis) for **Team Kangaroo**, **AI-aided pair**: **Maximilian Kraus** (`k12212960`) and **Fabian Spanring** (`k12209301`). *(In Phase I, the human-only pair was Angelina Das and Adina Bulai.)*

It documents:
- The key prompts used to build the starter pipeline and interactive visualization tool
- How AI outputs shaped our team coordination and implementation choices
- Which AI suggestions were accepted, modified, or discarded, and why
- Failure patterns observed during prompting and debugging
- Best practices derived for Phase II

*(For Fabian's log, see [`interactions_fabian.md`](interactions_fabian.md); for our combined summary, see [`ai_reflection_midpoint.md`](ai_reflection_midpoint.md)).*

---

## Summary: Failure Patterns & Best Practices

### 1. Failure Patterns Observed

- **Defaulting to white-box methods when phase boundaries are omitted:**
  Because my initial prompt described our overall project goals without explicitly stating the Phase I black-box constraint, the AI automatically generated white-box interpretability code (Grad-CAM heatmaps, penultimate `avgpool` feature extraction hooks, and latent-space t-SNE plots). I had to catch this and explicitly instruct the AI to strip internal model inspection out of the starter notebook.
- **Unprioritized breadth ("all over the place"):**
  Asking broadly to "train/evaluate/visualize" produced a large set of mixed visualizations without prioritizing which ones actually answered our core behavioral questions, requiring manual filtering during team discussions.
- **Silent preprocessing & hardware assumptions:**
  In the starter code, the AI silently added data augmentations (`RandomHorizontalFlip`, `RandomCrop`) that were never explicitly requested by the group, and hardcoded `pin_memory=True` without checking for a GPU, causing Colab CPU training to stall at ~6.3s per iteration (~50 min/epoch) until manually interrupted.
- **Session coupling in interactive prototypes:**
  The first working version of the interactive visualizer assumed the model had just been trained in the same notebook session, requiring follow-up prompts to decouple it into a standalone tool loading a saved `.pth` checkpoint.

---

### 2. Best Practices Learned

- **Ask for design concepts before generating code:**
  Prompting *"dont code yet, only give ideas"* before implementing the interactive visualizer produced four distinct architectural options and prevented wasted coding effort on an unsuitable layout.
- **State project rules and constraints in the very first prompt:**
  Explicitly defining the black-box boundary (`input -> output probabilities` only) and fixed preprocessing upfront prevents the AI from introducing forbidden methods or silent design changes.
- **Decouple visualization tools from model training early:**
  Designing interactive inspection tools around saved checkpoints (`.pth`) and cross-device loading (`map_location`) avoids expensive retraining loops and lets the whole team run the tool independently.

---

## Log of AI Interactions

### [TODO: YYYY-MM-DD]: Starter Notebook — Dataset, Modified ResNet-18, and Initial Visualizations

- **Who:** Max
- **Goal:** Set up a working baseline pipeline for Fashion-MNIST using the `kefth/fashion-mnist` ResNet-18 architecture and explore initial visualization possibilities across broad garment groupings.
- **Prompt (important ones):**
  ```text
  Our goal is to examine how the model handles different types of apparel, looking into common misclassifications, confidence drops, and feature importance across broad item groupings (such as seasonal or structural categories). 
  We also want to see how image transformations affect predictions and inspect internal representations to understand what visual features drive errors.
  
  The Dataset: [https://www.kaggle.com/datasets/zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
  
  Create a notebook to train/evaluate/visualize the model
  Use this architecture ResNET18: [https://github.com/kefth/fashion-mnist](https://github.com/kefth/fashion-mnist)
  ```
- **AI output summary:** Generated a 10-cell Jupyter notebook (`InitialModelAndVis.ipynb`) defining Structural and Seasonal garment super-groups, a dual Kaggle CSV / `torchvision` data loader, the adapted 3-stage `kefth` ResNet-18 architecture, a 15-epoch training loop, confusion matrices, confidence/entropy plots, transformation stress tests, Grad-CAM, and penultimate t-SNE projections.
- **Decision:** partially accepted
- **Why:** The data loader, super-category mappings, and modified ResNet-18 implementation gave a solid starting point, but the generated visualizations were unfocused and included white-box techniques (Grad-CAM, internal embeddings) unsuitable for Phase I.
- **Problems caused:** Introduced unrequested data augmentations (`RandomHorizontalFlip`, `RandomCrop`) and violated the Phase I black-box rule because the two-phase structure was not mentioned in the prompt.
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Reframing Analysis Strictly Around Phase I Black-Box Rules

- **Who:** Max
- **Goal:** Restrict the analysis pipeline strictly to black-box inputs and output probability distributions (`P(Y|X)`), removing all internal model access.
- **Prompt (important ones):**
  ```text
  The project is split into 2 phases, 
  Phase I: How does the model behave?
  In this phase, you will treat the model as a black box; you don’t look inside it. You only look at inputs and outputs and build up a picture of its behavior from that alone.
  ```
- **AI output summary:** Replaced internal hooks with a `BlackBoxModel` (`predict_proba`) wrapper, generating hierarchical error summaries (intra-group vs. cross-group), calibration curves (ECE), top-1 vs. top-2 decision margins, sliding-window input occlusion maps, and continuous transformation sweeps.
- **Decision:** partially accepted (used for team alignment, not final slides)
- **Why:** Provided a clear first look at black-box error patterns and helped coordinate in our 2nd team meeting which subsets and behaviors to prioritize, while Fabian built out the comprehensive 31-view notebook.
- **Problems caused:** none
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Auditing Starter Codeblocks & Resolving CPU Training Bottleneck

- **Who:** Max
- **Goal:** Verify that the four core setup/training cells in `Untitled6.ipynb` contained zero white-box leaks and diagnose slow execution in Colab.
- **Prompt (important ones):**
  ```text
  what do i need to change about these 4 codeblocks to be in line with Phase 1?
  [Attached Untitled6.ipynb]
  ```
- **AI output summary:** Identified three white-box remnants to remove (`TSNE` import in Cell 1, `return_features=True` in `ResNet.forward()` in Cell 3, and `embeddings` extraction in Cell 4). Also flagged from the execution traceback that Colab was running on CPU with `pin_memory=True` (~6.34s/iteration), recommending either a T4 GPU runtime or `pin_memory=torch.cuda.is_available()`.
- **Decision:** accepted
- **Why:** Cleaned the baseline notebook so it strictly respected Phase I constraints and eliminated hardware warnings.
- **Problems caused:** Training ResNet-18 from scratch without a GPU remained too slow for quick iteration, motivating the later switch to loading a pre-trained `.pth` checkpoint.
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Brainstorming Interactive Visualization Concepts (Options Before Code)

- **Who:** Max
- **Goal:** Explore feasible interactive visualization designs for Fashion-MNIST black-box error analysis before committing to code.
- **Prompt (important ones):**
  ```text
  I want to create an interactive visualization to interact with the Dataset, how could such a visualization look like, dont code yet, only give ideas
  ```
- **AI output summary:** Proposed four black-box interactive concepts without generating code:
  1. *The "What-If" Stress-Tester & Adversary Canvas* (live geometric/photometric sliders + movable occlusion cursor with real-time probability shift bars)
  2. *Macro-Group Confusion Matrix & Error Drill-Down* (click-to-filter image gallery)
  3. *Confidence & Uncertainty Landscape* (interactive scatter plot of confidence vs. decision margin)
  4. *Continuous Decision Boundary Explorer* (alpha-blending interpolation between two garments)
- **Decision:** accepted (selected Concept 1)
- **Why:** During group planning I volunteered to build an interactive tool since AI could accelerate UI coding. Asking for ideas first let me compare options and pick Concept 1, which aligned best with what I wanted to explore—letting users probe individual garments with transformations and occlusion in real time.
- **Problems caused:** none
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Implementing the Interactive "What-If" Stress-Tester

- **Who:** Max
- **Goal:** Build a working prototype of Concept 1 inside Jupyter/Colab (`interactiveVisualizer.ipynb`).
- **Prompt (important ones):**
  ```text
  Concept 1 seems very promising, can you create such an interactive visualizer
  ```
- **AI output summary:** Implemented `BlackBoxStressTester` using `ipywidgets`, combining class and outcome filters (`All`, `Correct`, `Misclassified`, `Cliffhangers`), live transformation sliders (rotation, scale, X/Y translation, contrast, brightness, Gaussian noise, horizontal flip), a configurable occlusion box (`Size`, `X`, `Y`, `Fill`), and a 3-panel plot comparing baseline vs. perturbed probabilities with a prediction-flip alert banner.
- **Decision:** modified
- **Why:** The interactive UI and live probability bar charts worked well out of the box, but the code expected the model to be trained in the same session right before running.
- **Problems caused:** Could not be launched standalone without re-running the training loop on every startup.
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Decoupling Visualizer into a Standalone Tool with Cross-Device `.pth` Loading

- **Who:** Max
- **Goal:** Run the interactive visualizer independently using a pre-trained `.pth` model file that was zipped and trained on another machine.
- **Prompt (important ones):**
  ```text
  if i have a pth file of the model can i jsut run the tool standalone?
  the pth. file is from another device and ziped is that a problem?
  ```
- **AI output summary:** Provided a standalone initialization block that unzips outer `.zip` archives (while safely preserving PyTorch's native zip-based `.pth` format), maps weights across devices via `torch.load(..., map_location=device)`, strips any `module.` prefixes, and runs a single evaluation pass on the test set to populate baseline probabilities.
- **Decision:** accepted
- **Why:** Eliminated the need to retrain the model locally and allowed anyone on the team to run the interactive tool using our shared model checkpoint.
- **Problems caused:** Running the visualizer cell in a fresh runtime initially threw `NameError: name 'raw_test_dataset' is not defined` because the dataset loader had not been executed in that session; resolved in the next step by adding a lightweight test-set loader snippet.
- **Time spent verifying:** [TODO: XX minutes]

---

### [TODO: YYYY-MM-DD]: Fixing `NameError` in Standalone Runtime Initialization

- **Who:** Max
- **Goal:** Resolve `NameError: name 'raw_test_dataset' is not defined` when launching `BlackBoxStressTester` in a clean notebook session.
- **Prompt (important ones):**
  ```text
  NameError: name 'raw_test_dataset' is not defined
  ```
- **AI output summary:** Provided a self-contained setup snippet to load `FashionMNIST` (`raw_test_dataset` for unnormalized display/perturbations and `eval_dataset` for normalized inference) and precompute `probs` and `targets` before instantiating `BlackBoxStressTester`.
- **Decision:** accepted
- **Why:** Fixed the execution order dependency so the standalone visualizer launches reliably from top to bottom.
- **Problems caused:** none
- **Time spent verifying:** [TODO: XX minutes]
