
# AI Interaction Log - Phase II (Adina)

This log tracks our AI interactions and reflections during Phase II (White-Box Model Interpretability & Internal Representation Analysis) for **Team Kangaroo**, **AI-aided pair**: **Adina Bulai** (`k12545112`) and **Angelina Das** (`k12503533`). 

It documents:
- The key prompts used across our investigation and presentation prep
- How AI outputs shaped our analytical direction, code, and visual designs
- Which AI suggestions were accepted, modified, or discarded, and why
- Failure patterns observed during prompting, debugging, and verification
- Best practices applied from Phase I and refined in Phase II

---

## Summary: Failure Patterns & Best Practices

### 1. Failure Patterns Observed
- **Architecture & preprocessing hallucination before inspecting source files:** Before reading `model.py` and `train.py` from the `kefth/fashion-mnist` repository, the AI assumed a standard 4-stage ImageNet ResNet (`net.layer4`) and guessed standard normalizations (`0.5` or `0.2860`), causing `AttributeError` crashes and silent accuracy drops (`1.70%`–`62.30%`) until we inspected the repo code directly and verified against our exact `94.59%` test accuracy target.
- **Stale hardcoded indices across model checkpoints:** When our team unified around Fabian's shared checkpoint (`kefth_resnet18_fmnist_e15_s42.pt.zip`), earlier AI-generated scripts still hardcoded sample indices (`#9133`, `#7258`, `#6127`, `#8278`) and specialized channel IDs (`#30`, `#36`, `#182`, `#205`) from a prior checkpoint—producing misleading outputs (including an example the new model actually predicted correctly) until rewritten to dynamically mine the active checkpoint.
- **Over-generation and visual clutter ("breadth over clarity"):** Because AI made it effortless to generate dense plots, multi-panel grids, and text-heavy diagnostics, initial outputs risked overwhelming our strict 10-minute presentation limit and violating our instructor's preference for clean, visual-first slides—requiring repeated filtering, larger typography, and merging redundant slides.
- **Context loss and repetitive prompting overhead:** Across long sessions, constraints (such as avoiding overlap with the human-only pair's Grad-CAM work, skipping certain slides, or keeping speaker notes concise) occasionally drifted, requiring explicit reminders and manual verification against team baselines.

### 2. Best Practices Learned
- **Verify model baselines and data pipelines first:** Always assert exact test accuracy (`94.59%`) and inspect repository source definitions (`model.py` / `train.py`) before trusting internal layer hooks, neighbour counts, or logit decompositions.
- **Replace hardcoded indices with dynamic dataset queries:** Write analysis scripts that programmatically select representative errors, controls, and top selective channels from the active model's predictions rather than hardcoding sample IDs across runs.
- **Coordinate pair boundaries before generating code:** Explicitly telling the AI what the human-only pair was already building (Grad-CAM) steered us away from redundant pixel heatmaps toward complementary representation-level methods (layer-wise $k$-NN trajectories and channel selectivity/logit decomposition).
- **Separate conceptual design, coding, and presentation polishing:** Asking the AI to explain concepts in plain English before coding lowered the entry barrier to unfamiliar XAI methods, while iteratively tightening visuals and speaker notes turned raw technical findings into clear, scannable slides.

---

## Log of AI Interactions

### 1. Translating Phase II Guidelines & Aligning Pair Roles
- **Prompt:**
  ```text
  Let me start by telling u the info we have for part 2 first. BTW, I am in the AI pair now [...]
  Additionally, here s what my human-pair groupmates said they wanted to implement: so i think saliency maps, attention maps, K-nearest neighbors or gradcam would be easiest. im gonna start with gradcam
  Please make a summary of what needs to be done and explain a bit so i know we re on the same page
  [...]
  first, can u please tell me where to look for findings? do u think we can investigate the camouflaged errors and why exactly the shirts get mixed up for pullovers and tshirts (besides the obious fact that they look alike)?
  can u explain this a bit more?

Output summary: Summarised Phase II requirements, explained white-box interpretability concepts in plain English, and proposed investigating upper-body confusions (Shirt $\leftrightarrow$ Pullover / T-shirt/top / Coat) and high-confidence "camouflaged" errors across layer representations and channel activations to complement the human-only pair's Grad-CAM work.
Decision: accepted
Why: Established a clear shared research direction with our teammates (upper-body overlap and overconfidence) while avoiding duplicate pipelines and lowering the learning curve on white-box methods.
Problems caused: none




