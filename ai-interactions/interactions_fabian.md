# AI interaction record: Fabian Spanring (AI-aided pair, Phase I)

**Tool:** Claude Code (Claude desktop app), one conversation per work step.
**Period:** 15 Oct to 9 Nov 2026 (Phase I), plus a refinement on 3 Dec 2026 after the midpoint feedback.
**Source:** prompts are copied from the Claude Code session logs (verbatim, typos kept, `[…]` = shortened).
AI outputs are summarised. Numbers come from the notebook or from scripts that were re-run.
This version replaces the three-prompt summary submitted at the midpoint. It was drafted with the AI from the same logs.

**Legend:** ✅ accepted · ✏️ modified / refined · ❌ rejected

| # | Date | Step | AI suggestion | Decision |
|---|---|---|---|---|
| 1 | 15 Oct | Topic ideas | 5 topics, including toxicity bias and CLIP | ✏️ two topics replaced after our objection |
| 2 | 23 Oct | Dataset and model | Fashion-MNIST is a weak pick, use DeepFashion + FashionCLIP | ❌ group chose Fashion-MNIST + ResNet-18 |
| 3 | 1 Nov | Broad black-box analysis | Notebook with 31 visualisations, model retrained | ✅ used as the base, Phase II leads removed |
| 4 | 6 Nov | Selecting the key views | 9 views selected, 4 own claims corrected, 2 extra seeds | ✏️ claims rewritten |
| 5 | 7 Nov | Midpoint slides | Story led by V23, 6–8 slides | ✏️ only V10, V3 and V27 for my part |
| 6 | 9 Nov | This record | Draft from the logs, 9 prompts | ✏️ shortened by me to 3 prompts (midpoint version) |
| 7 | 3 Dec | Refinement after feedback | Challenge our own claims, test them | ✏️ 3 claims weakened, 1 new finding |

---

## 1 · Topic ideas (15 Oct)

**Prompt:** `give me 5 topics which I can choose from please`

**AI suggestion:** five topics with Phase I / Phase II sketches, among them bias in toxicity classifiers and a CLIP-based topic.

**Our objection:** `the problem is the toxicity and the clip style is already in the slides the lecturer presented today in the zoom meeting`

**AI response:** agreed that topics shown as lecture examples are likely to be picked by other groups and score lower on originality, and replaced them (AI-text detectors vs. non-native writers; object detection at night and in bad weather).

**Decision:** ✏️ modified. Two topics went to the group meeting. The group later chose a different topic (see 2).

## 2 · Dataset and model (23 Oct)

**Prompt:**
```
are these good datasets we can use for the tasks at hand?
also are these good for the tasks we should do??
https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html
https://github.com/zalandoresearch/fashion-mnist
```
Follow-up: `can you find me a pretrained model`

**AI suggestion:** Fashion-MNIST is "technically usable but a weak pick": it is a teaching dataset (low originality), the main finding is already known (shirt, T-shirt, pullover and coat get confused), and it has no metadata to slice by. Recommended DeepFashion with FashionCLIP (zero-shot) and Marqo-FashionSigLIP as a comparison model.

**Decision:** ❌ rejected. The group chose Fashion-MNIST with the ResNet-18 from `kefth/fashion-mnist`.

> TODO (Fabian): add the group's reason for choosing Fashion-MNIST.

**In hindsight:** the AI's warning was correct. Phase I first rediscovered the tops confusion (V2, V3), and the midpoint feedback asked for analysis beyond such tables. This is why the refinement in section 7 goes into individual errors and their training neighbours.

## 3 · Broad black-box analysis (1 Nov)

**Prompt:** `I said that I will try to create as many visualisations as possible with the stuff I was given, best would be if they say something out for us to finish the tasks we have, can you create me a jupyternotebook with such things so I have this finished and can look at all the different visualistations`

**AI output:** `GroupMaxFabian/Phase1_BlackBox_Visualizations.ipynb`: 31 visualisations, each with a takeaway computed from the data. After training, the model is only reachable through a `predict_proba(images) → probabilities` wrapper, so no weights, activations or gradients are used (Phase I rule). The AI ran the notebook on the GPU, fixed plots that read wrongly (V30, V11) and added a `.gitignore` for data and model cache. It also pointed out that the notebook only counts as work of the AI-aided pair.

**Training setup:** the AI retrained the model "with the same settings" as Max's starter notebook `InitialModelAndVis.ipynb`: AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, 15 epochs, random horizontal flip and 2-px padded crop. It kept the data on the GPU because of Windows/DataLoader problems. Result: 94.53 % test accuracy (Max's notebook: 94.22 %).
- This recipe is neither the reference repository's (`kefth/fashion-mnist/train.py`: no augmentation, Adam) nor the human-only pair's (Adam, horizontal and vertical flips, rotation, translation, 92.10 %).
- The records do not show that anyone explicitly chose the augmentation. It came with the AI-generated starter code. As a result, the two pairs analysed two separately trained models.

> TODO (Max): confirm that the augmentation in `InitialModelAndVis.ipynb` was taken over from the AI-generated code.

**Decision:** ✅ accepted as the base of the AI-aided pair's Phase I work. I removed the "leads for Phase II" section from the notebook afterwards.

## 4 · Selecting the key visualisations (6 Nov)

**Prompt:** `give me a detailed describtion of the "best" or most valuable visualisations, and so that I can give these ones with screenshots maybe to my team, and what they say`

**AI output:** a document "Phase I: Key Visualisations" with 9 views (V2, V4, V12, V16, V20, V22/V23, V27, V26, V25), each with how to read it, what it says and its limits. Without being asked, the AI re-checked its earlier claims and trained two more models with different seeds. It then corrected four of its own statements:

| Earlier claim (1 Nov) | Check | Corrected claim |
|---|---|---|
| "Some errors are probably wrong labels" (V23) | Random sample of 40 of the 175 candidates, inspected visually | Mostly ambiguous garments, a handful clearly mislabelled, a few real model failures |
| "Blurred images collapse into Bag" (V25) | Same analysis on 3 training runs | Rotation/upside-down → Bag holds in all 3 runs. The class predicted under strong blur or noise changes between runs |
| "The model behaves like a look-alike matcher" (V22) | 10-nearest-neighbour vote in PCA-50 pixel space as a classifier | Too strong: the vote reaches 85.8 % vs. the model's 94.5 % |
| "Errors are fragile" (V27): erasing one patch flips 75–92.5 % back | Same test on correct predictions | Not specific to errors: one patch also changes ≈ 65 % of correct Shirt predictions |

The seed check (seeds 42 + 2 more): accuracy 94.5–94.7 %, and the same four classes were the hardest in every run.

**Decision:** ✏️ modified. The corrected wording went into the document for the team.

**Honest note:** these checks were started by the AI, not requested by me. I accepted the broad notebook first and only got the verification as a side effect.

## 5 · Midpoint presentation (7 Nov)

**Prompt:** `we are creating the presentation now, what would be the best things to do`

**AI suggestion:** for a 5-minute video, 6–8 slides with one finding per slide as the title. A story led by V23 ("Shirt or T-shirt? model vs. label"), then V2/V4, V26/V25, V22/V23, V27, the human-only pair, an AI4VIS reflection and the Phase II plan. It also listed missing repo files (`README.md`, `ai_reflection_midpoint.md`) and the two different accuracies.

**Our decision:** `we would like to show vis 10 and something else my partner did, so that would be my part` → ✏️ modified: my part is V10 (output-space map), V3 (error flows) and V27 (occlusion).

**Follow-up outputs:**
- **V10 rebuilt as a 3-step slide.** The AI pointed out that the notebook's V10 computes the share of camouflaged errors (26 %), but the plot does not show which errors they are. It added a new comparison: camouflaged errors have a median confidence of 95 % (64 % for the other errors), and 70 % of them have ≥ 90 % confidence (5 % of the other errors).
- **V3 slide:** `I would like to have one slide with the visualisation 3 please and also a little text next to it please`. Numbers checked against the notebook (82, 69, 46; top 5 = 47.7 %).
- **V27 text:** `give me a short text for this visualisation too please`

**AI failure pattern observed:**
- The occlusion text again called the errors "fragile, borderline decisions", although the AI had retracted exactly this claim the day before (section 4). A new conversation had lost the correction.
- The AI did mark its anatomical reading ("neckline", "chest", "coat opening") as its own interpretation. The notebook only says "top-centre" and "middle-centre".

**What was submitted:**
- The deck used the notebook's V10 figure, not the rebuilt 3-step version, plus V3 and V27 with a short method text. The "fragile" sentence was not on the slides.
- The AI's suggestion to include an AI4VIS reflection and a comparison of the two pairs was not implemented in the video. The midpoint feedback criticised exactly this.

## 6 · Writing the AI record (9 Nov)

**Prompt:** `I pulled the notes from the other people, I need to put some thing for the AI too do that please for me in the same way as Max did, and then I can rewrite it in case I dont like it`

**AI output:** a draft with 9 prompts taken word for word from the logs, plus a reflection. It flagged:
- that one prompt in my own draft could not be found in the logs
- that the "fragile" wording on the occlusion slide had already been corrected
- that `ai_reflection_midpoint.md` was missing from the repo root
- that my student ID in `team-info.json` might contain a typo

**Decision:** ✏️ I shortened the record to three prompts (`not more than three prompts`). The midpoint record therefore did not show the corrections and decisions above. This version restores them.

---

## 7 · Refinement after the midpoint feedback (3 Dec 2026)

**Context:** the feedback asked us to make clear how the images were embedded, to explain the highlighted areas in the output-space map, and to go beyond metrics and tables. It also asked us to work with the AI as a collaborator. I asked the AI to argue against our own Phase I claims and to test each objection, using black-box methods only.

Script: `GroupMaxFabian/phase1_followup/phase1_followup_compute.py`. It reproduces the notebook exactly (94.53 %, 547 errors, 143 camouflaged, occlusion flip rates 75 / 92.5 / 92.5 %). All numbers: `GroupMaxFabian/phase1_followup/phase1_followup_numbers.json`. Slides: `GroupMaxFabian/phase1_followup/slides/`.

### 7.1 "26.1 % of the errors are camouflaged": is this a t-SNE artefact?
- **Objection:** t-SNE distorts neighbourhoods, so "sitting inside another cluster" could be a 2-D effect.
- **Answer:** no. Camouflage is defined in the full 10-d log-probability space: at least 8 of the 10 nearest neighbours of the error are correct predictions of the predicted class. The 2-D map only displays it.
- **Second objection (AI):** the number depends on the parameters. Tested for k ∈ {5, 10, 20} neighbours and thresholds {0.7, 0.8, 0.9}: between **14.3 % and 35.8 %** of the errors. With plain probabilities instead of log-probabilities: 44.8 %.
- **Consequence:** the slide reports 26 % *for k = 10, ≥ 8/10*, with the range 14–36 %. The finding is that a sizeable group of errors sits inside another class's output cluster. The exact share depends on the definition.

### 7.2 "No output-based check can flag them" (notebook V10 takeaway): is this true?
- **Test:** how well do output-based scores separate camouflaged errors from correct predictions?

| Score | Camouflaged errors vs. correct (AUROC) | Other errors vs. correct (AUROC) |
|---|---|---|
| 1 − confidence | 0.84 | 0.97 |
| Logistic regression on the 10-d log-probabilities (5-fold CV) | 0.80 | 0.93 |

- **Operating point:** rejecting every prediction below 90 % confidence catches **30.8 %** of the camouflaged errors but **95.3 %** of the other errors, at the cost of 9.1 % of the correct predictions.
- **Consequence:** ❌ the original claim was too strong. New wording: they are *much harder* to detect from the outputs, and a 0.90 threshold misses 69 % of them.

### 7.3 Are camouflaged errors just "confident errors" under a new name?
- **Test:** 99 of the 118 errors with ≥ 90 % confidence are camouflaged (84 %), and 69 % of the camouflaged errors have ≥ 90 % confidence.
- **Consequence:** the two largely overlap. The output-space definition adds one thing: the *whole* output vector looks like a correct prediction of the other class, not only the maximum probability. The slide says this explicitly.

### 7.4 Why is the model confidently wrong? Look-alike vs. label noise vs. ambiguity
- **Hypotheses (AI):**
  - (a) the test image resembles *training* images of the predicted class (look-alike)
  - (b) the test label is wrong
  - (c) the garment is genuinely ambiguous
- **Test:** independent of the model, as in V22/V23. Raw pixels are reduced to 50 principal components (fitted on the 60,000 training images, 86.3 % of the variance), and we take the 10 nearest training images (Euclidean). We count how often their majority label equals the model's prediction.

| Group | n | Majority of training neighbours = prediction | 95 % CI |
|---|---|---|---|
| Correct predictions | 9,453 | 89.0 % | 88.4–89.7 % |
| **Camouflaged errors** | 143 | **62.2 %** | 54.1–69.8 % |
| Other errors | 404 | 44.3 % | 39.5–49.2 % |

- Fisher's exact test, camouflaged vs. other errors: odds ratio 2.07, p = 3 × 10⁻⁴.
- **Robustness:** the effect holds for all 9 camouflage definitions from 7.1: 57–68 % vs. 42–46 %, odds ratio 1.7–2.5, p < 0.01.
- **V23 criterion** (≤ 2 of 10 neighbours carry the true label, and the majority equals the prediction): 44.8 % of the camouflaged errors vs. 27.5 % of the other errors. 64 of the 175 V23 candidates are camouflaged.

**What the numbers support:** camouflaged errors are more often images that resemble training images of the *predicted* class in pixel space. This supports (a) for a majority of them.

**What they do not show:**
- Pixel neighbours cannot separate (b) from (c). That needs visual inspection, and the earlier sample (section 4) suggests mostly ambiguity.
- 32 of the 143 camouflaged errors (22 %) have training neighbours that mostly carry the *true* label. Example: #5672, label T-shirt, 7 of 10 neighbours are T-shirts, but the model says Shirt at 99.8 %. Pixel similarity does not explain these. This is a question for Phase II (internal representations), outside the black-box scope.
- The model is not a pixel look-alike matcher overall (vote accuracy 85.8 % vs. 94.5 %). The effect describes a subgroup of the errors.

### 7.5 Occlusion: are the top confusions "fragile"?
- **Test:** the same single-patch test (6 × 6 patch, stride 2, pixels set to 0 = background, 144 positions) on 200 random correct predictions of the source class.

| Group | A single patch changes the prediction |
|---|---|
| Shirt → T-shirt errors (n = 40) | 85 % (flip back to Shirt: 75 %) |
| Shirt → Coat errors (n = 40) | 100 % (flip back to Shirt: 92.5 %) |
| T-shirt → Shirt errors (n = 40) | 92.5 % (flip back to T-shirt: 92.5 %) |
| Correct Shirt predictions (n = 200) | 64 % (52 % if confidence > 0.9) |
| Correct T-shirt predictions (n = 200) | 30 % (15.5 % if confidence > 0.9) |

- **Consequence:**
  - For T-shirt → Shirt, the sensitivity is specific to the errors (92.5 % vs. 30 %).
  - For errors whose true class is Shirt, the baseline is already high (64 %). "Fragile" therefore describes Shirt predictions in general, not only the errors.
  - The slide shows both numbers.

### Open after this refinement
- Whether the 64 camouflaged V23 candidates are label errors or ambiguous garments needs a manual check of the images.
- The 32 camouflaged errors without pixel look-alikes are handed to Phase II.
- None of these checks was repeated on the human-only pair's model (different training). The comparison slide must say that the two pairs' numbers come from different models.
