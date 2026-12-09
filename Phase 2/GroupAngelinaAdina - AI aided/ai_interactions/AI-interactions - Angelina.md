# AI Interaction Log - Phase II (Angelina)

This log tracks my AI interactions and reflections during Phase II (What did the model learn?) for **Team Kangaroo**, **AI-aided pair**: **Angelina Das** (`K12503533`) and **Adina Bulai** (`K12545112`).

It documents:
- The key prompts used(modified for simplicity)
- How AI outputs shaped our analysis and implementation choices
- Which AI suggestions were accepted, modified, or discarded, and why
- Failure patterns observed during prompting and debugging
- Best practices derived from this phase

---

## Summary: Failure Patterns & Best Practices

### 1. Failure Patterns Observed

- **Confident interpretation ahead of evidence:**
  The AI proposed a hypothesis (camouflaged errors are a distinct mechanism) and wrote fluent explanations for it. Controls we added later (margin-matched ablation) showed it was largely a margin effect. Two other results also needed correcting after we read the numbers: a cumulative-evidence figure normalised by the net evidence (values above 1 and meaningless "channels for 50%" counts), and a margin-matched estimate that depended on three images in one bin.
- **Hard-coded assumptions:**
  The first versions of the code assumed fixed class indices (Shirt, T-shirt), fixed normalisation constants and an expected accuracy. These had to be removed on request, and one hard-coded accuracy check would have given a false warning on a retrained model.
- **Compute assumptions:**
  The first probe-fitting cell used CPU-bound scikit-learn, so it ran for over 14 minutes even on a T4 GPU runtime until we replaced it with a GPU version.
- **Suggestions that ignored project rules not yet stated:**
  Before we pasted the AI-pair/human-pair rules, the AI suggested merging our pipeline with the other pair's. It withdrew this once it saw the brief.

---

### 2. Best Practices Learned

- **State the rules and the shared model in the first prompt:**
  Pasting the pair rules and naming the checkpoint upfront prevents suggestions that conflict with the assignment.
- **Ask for a structured problem statement before code:**
  Prompting *"structure the problem we should be investigating and give me the methods and visualisations"* produced one central question, sub-questions Q1-Q5, and the result that would support or contradict each one, which kept later code focused.
- **Ask for code that reuses existing notebook variables and prints sanity checks:**
  The generic versions (using the notebook's own `net`, `test_dataset`, `class_names`, `df`) print accuracy and check weights against the Phase 1 CSV, which catches wrong checkpoints early.
- **Treat every AI interpretation as a hypothesis and add controls:**
  Random-channel baselines, margin matching, sample sizes on every figure and probe-accuracy baselines were what separated supported claims from fluent ones.
- **Check the runtime device and split long jobs into timed cells:**
  Printing the device and per-step timing makes it obvious which step is slow.
- **Keep the process log as you go:**
  Corrections are easy to forget once the notebook looks clean.

---

## Log of AI Interactions

### Reviewing Phase 1 Notebooks and Choosing a Direction

- **Prompt (important ones):**
  ```text
  here is a project I’m working on, these are the project files for context
  We are in the phase 2 of our project and want to look into our model and understand its predictions and errors better
  What are the best methods to visualise the functioning of the model ```
(plus uploads of our Phase 1 notebooks and the other pair's Phase 1 and notebooks)
  
- **output summary:** Summarised our Phase 1 findings (Shirt confused with T-shirt/Pullover/Coat; Sandal→Sneaker), proposed hypotheses and technique pairs (Grad-CAM, kNN, layer-wise probes), 

| Visualisation | Main Research Question |
| :--- | :--- |
| **Counterfactual occlusion** | Which image regions cause the wrong prediction? |
| **Class-specific Grad-CAM** | Why does the model favour one class over another? |
| **Feature-space analysis** | Why are two clothing classes not separated? |
| **Nearest-neighbour investigation** | Which training examples resemble the error? |
| **Layer-wise activation comparison** | Where does the representation become misleading? |
| **Misclassification clustering** | Are there recurring patterns in the model's failures? |
| **Integrated Gradients** | Which individual pixels influence the decision? |


Since our Human Aided pair had already decided to work on Grad-Cam, K-NN and saliency 

The other memebr of the AI-aided pair choose to explore-
Layer-by-Layer Representation & Nearest-Neighbor Analysis
 and Channel Specialization & Logit Decomposition

- **Decision:** partially accepted but implemented by other members in the team
- **Why:** It was good planning baseline on where and how we can start our Phase 2. but these methods were already discussed in the team and were going to be implemented. so I decided other ideas to investigate our model behaviors

---

### Planning Methods That Differ from the Other Pair

- **Prompt:**
  giving context on what the human-pair decided to do and what Adina decided to explore as part of the AI group
 
  ```text
  Give me ideas for investigating and visualising the model behavior that are different from what I already shared 
  ```
- **output summary:** the initial table of ideas overlapped with the other pair's kNN + Integrated Gradients pipeline, then a list of non-overlapping methods (channel ablation, per-layer probes, attribute probes, feature patching, training-image influence), and finally one central question - *why does the model make confident errors, and how do they differ mechanistically from boundary errors and correct predictions?* - with sub-questions 
- **Decision:** accepted
- **Why:** finally got a list of ideas that I hadn't thought of before and looked worth investigating
- **Problems caused:** The AI lost some context but maybe thats just some problems with using free versions. so had to prompt a few more times so that context stayed but eventually I was happy with the list of visualisations and exploration directions that were suggested

---

### Problem Statement: High-Confidence "Camouflaged" Errors
Prompt: how can we further investigate the camouflaged errors and better understand why these errors were caused and what visualisations might help. How do we test this without repeating the other pair's kNN + Integrated Gradients pipeline


**AI OUTPUT SUMMARY:**
I'd break it into five tests, each comparing three groups (correct, camouflaged, other errors) with controls:

Q1 · Linear probes per layer. Fit logistic-regression probes on pooled layer-1, layer-2 and layer-3 features and compare with the model's own output. Tests where in the network the true class stops being supported and the wrong class takes over.

Q2 · Necessity vs sufficiency. On correctly classified images, zero the channels selective for the true class (necessity) and, separately, implant the rival class's selective channels at their typical value (sufficiency), each against random-channel controls. Tests whether missing true-class evidence matters more than extra rival evidence.

Q3 · Margin-matched ablation. Ablate the predicted class's selective channels, bin both error groups by logit margin, and compare flip rates inside shared bins with confidence intervals. Tests whether the robustness of camouflaged errors is really a margin effect.

Q4 · Training-image influence. Compute last-layer gradient influence with the loss on the true label; the most negative scores are training images that push toward the error. Compare their labels with random training images and inspect examples. Tests whether inconsistently labelled training images drive the errors.

Q5 · Counterfactual edit size. Optimise a small L1/total-variation edit that turns each error into its true class and compare edit size between groups. Tests whether the groups differ in how much change is needed to fix them.

These build on the channel-selectivity grids, decision-direction plots and ablation curves from the first round.

**Decision:** partially accepted

**Why:** i liked that the problem was broken down into smaller parts that were clear and easier to understand. aftealthough the initial version of plots that were suggested weren't sofisticated enough so i wanted to get richer visualisations

---

### Interpreting the Full Run, Hypothesis Verdict, and Richer Visualisations

- **Prompt:**

  ```text
  can you expalain in details and summarise each of the plots and their labels. also i dont like the line plots i wish they were more sophisticated 
  ```
  
- **output summary:** Verdict that the hypothesis was largely not supported: camouflaged errors resisted ablation mostly because of larger logit margins (median 3.6 vs 1.05), probes showed errors were already atypical at layer 1, and the influence analysis suggested ambiguous training labels. Also a per-plot walkthrough, six replacement visualisations (V1-V6: margin-erosion ridgelines, probe barcodes, channel-evidence barcode, raincloud plots, culprit mosaic, decision-plane map), and a merged notebook with each cell placed next to the one it replaces.
- **Decision:** accepted
- **Why:** The negative result was more informative than the original hypothesis, and the new views show distributions and per-image structure that a mean line hides.

---
### AI's interpretation of the visualisation and outputs

- **Prompt :**
  ```text
  how would you intepret and summarise the results of hypothesis 
  ```
- **output summary:**
The hypothesis: camouflaged errors are not a distinct mechanism. They are large-margin errors in a region where the labels overlap.
Label noise is a contributor, not the whole story. Only 19% of errors have a suspect neighbour, so about 81% don't. The other errors need other explanations (boundary difficulty, low resolution, training recipe).
The galleries are the strongest evidence. The 0.5% strict-suspect figure is small, partly because the criterion (≥90% confident, 20 nearest neighbours) is conservative..
- **Decision:** accepted
- **Why:** the AI's intepretation of the results are alignmened with my personal understanding of the model behavior
---



### Explaining the Influence Counts and Auditing Training Labels

- **Prompt (important ones):**
  ```text
  what do you mean by pulls 88 errors? also can you also visualise the issues in the training data labels so that svery clear that the model learnt it wrong bcuz of the errors form the training label and also what other reasons are there why the model accuracy is less
  ```
- **output summary:** Explained that "pulls 88 errors" means one training image appears in the top-10 opponent lists of 88 test errors (a ranking, not proof of cause). It rebuilt V5 as a contradiction matrix with a concentration chart and paired galleries, wrote a training-label audit (V7) with a pair-level correlation, a dose-response chart and a gallery of contradictory images, and listed other reasons for the accuracy ceiling, backed by a literature search on Fashion-MNIST label noise.
- **Decision:** accepted
- **Why:** The improved V5 was easier to read, and after looking into various forums online i realised that the FashionMnist dataset has some ambiguous labels that affect the model training . V7 is correlational evidence, not proof, and the decisive retrain-without-suspects test is not done. 

---

