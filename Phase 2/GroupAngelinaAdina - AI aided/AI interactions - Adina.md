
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


### 2. Structuring the Phase II Notebook & Pivoting Away from Grad-CAM Overlap
- **Prompt:**
  ```text
  ok so the code i have so far is the one im attaching Should i make a new notebook or continue working on this one? what do u think?
  [...]
  Lets take ot more slowly for now im working on technique 1 [...] for now i got this error: AttributeError: 'ResNet' object has no attribute 'layer4'
  [...]
  thanks, now lets do technique 2 [...] also isnt this lowkey overlapping w what my groupmate is doing that i mentioned earlier in this conversation?

Output summary: Advised creating a dedicated Phase II notebook loading saved weights rather than retraining; fixed the layer4 crash after discovering the modified kefth ResNet-18 uses 3 residual blocks (layer1–layer3, ending at 256 channels); and pivoted Technique 2 from Grad-CAM to Channel Specialization & Logit Gap Decomposition so our analysis would not duplicate the human-only pair's spatial Grad-CAM heatmaps.  
Decision: modified   
Why: Splitting spatial pixel attribution (human-only pair) from internal feature-space and channel-logit mechanics (AI-aided pair) created a much stronger cross-pair comparison.   
Problems caused: Initial AI code assumed a standard 4-block ResNet (layer4) and unverified input normalization, requiring debugging and a subsequent normalization sweep to match Phase I probabilities.


### 3. Re-aligning Pipeline to Shared Team Checkpoint (94.59% Model)
- **Prompt:**
  ```text
  ok so we bumped into a new issue my groupmate correctly pointed out that we used different weights and stuff for the model in phase 1, and we should all stick to the same ones
  However the info we have frpm my teammate is the weights as a .pth and a .npz file how do we connect that with the code we have?
  [...]
  Verified Test Accuracy: 62.30% (Target: 94.53%)

Output summary: Helped load teammate's shared checkpoint (kefth_resnet18_fmnist_e15_s42.pt.zip), inspected model.py and train.py, tested candidate pixel scalings until hitting the exact 94.59% test accuracy (transforms.Normalize((0.2860,), (0.3530,))), and built a unified data-extraction cell generating df, features_256, and error subgroup masks (camo vs. other_err).   
Decision: accepted (after verification)   
Why: Ensuring both pairs analyzed the exact same trained weights and preprocessing was essential for valid cross-pair comparison.   
Problems caused: Multiple intermediate errors (IndexError, IsADirectoryError on .pt.zip, CPU/GPU mismatch, and 62.30% accuracy under default train.py MNIST normalization) required iterative troubleshooting before achieving exact alignment.   


### 4. Adapting Technique 1 (Layer-by-Layer $k$-NN Trajectories) & Visualization Design
- **Prompt:**
  ```text
  ok but now the new issue is that we need to adapt what we did for phase 2 again! Lets start with layer repr and nearest neighb [...] So as u can see its not rlly good anymore, nor do i have a csv to see which examples to choose from now
  [...]
  I have max 2 pages for this and it seems like my prof does not wanna see any tables or written outputs, only visualisations and stuff
  [...]
  can u make the writing a bit bigger on the picture? also for each picture instead of saying shirt (arrow) tshirt, u can directly say predicted vs true and confidence

  
Output summary: Replaced stale hardcoded sample IDs with dynamic queries mining Fabian's 94.59% checkpoint across distinct failure regimes (#5806 Early Camouflage Shirt $\rightarrow$ T-shirt, #6928 Early Camouflage Shirt $\rightarrow$ Coat, #9945 Progressive Drift T-shirt $\rightarrow$ Shirt, #8688 Texture-to-Shape Ankle boot $\rightarrow$ Sandal) plus a correctly classified Shirt control. Designed a slide-ready stacked horizontal bar chart (phase2_knn_trajectories.png) with enlarged bold typography replacing console tables.   
Decision: modified   
Why: Dynamic mining prevented stale examples from previous checkpoints, and visual stacked bars directly satisfied our instructor's requirement for visual-only evidence.   
Problems caused: Required two visual refinement rounds to increase font sizes and simplify subplot headers so labels remained legible when scaled onto presentation slides. 

### 5. Adapting Technique 2 (Channel Selectivity, Logit Decomposition & Spatial Maps)
- **Prompt:**
  ```text
  ok now lets redo the second method (Channel Specialization & Logit Decomposition) so it matches the new weights and variables
  [...]
  and this is the inference i had last time, which most probably needs to be redone in a similar manner
  
Output summary: Updated channel analysis to compute true class selectivity (in-class minus out-of-class mean activation) on Fabian's model—identifying Channels #215 (T-shirt/top), #187 (Pullover), #210 (Coat), and #45 (Shirt)—decomposed exact logit gaps (+6.04 to +7.86 on camouflaged errors), mapped 7x7 spatial activations, and rewrote the analytical interpretation to match the updated metrics.
Decision: accepted (used in repository/analysis; kept presentation focused on core visuals to fit time limits)
Why: Provided quantitative proof of how rival channel activations and negative true-class linear weights combine to push raw Shirt logits negative (-1.09 to -0.13) and drive >99.5% false confidence.
Problems caused: none

### 6. Slide Synthesis, Speaker Notes & Midpoint/Final AI Reflection
- **Prompt:**
  ```text
  ok now ive met up w my teammates and we decided what we want to have in the presentation. I need to work on my slides now and id like some help w the content [...]
  i did a trial run and realised our presentation is too lomg. I removed a couple of slides but i need help shortening the text of a couple more
  [...]
  ok now i need to work on the ai vs human interaction but we re a bit behind as in we need to redo something from the midpoint

Output summary: Drafted concise slide bullets, APA 7th citations (Xiao et al., 2017; Noever & Noever, 2021), and pointing-cued speaker notes across both Phase I and Phase II slides; merged two layer-by-layer slides into one; trimmed speaker scripts to fit the strict 10-minute presentation limit; and synthesized both pairs' artifacts to complete the midpoint comparison table and AI workflow reflection.
Decision: modified
Why: Rewriting and condensing the drafts ensured the presentation stayed technical, non-repetitive, and strictly within time constraints while accurately reflecting our team's real workflow friction.
Problems caused: Early slide drafts overlapped with previous slides or ran too long during trial runs, requiring iterative shortening and human judgment on which visualizations to cut


