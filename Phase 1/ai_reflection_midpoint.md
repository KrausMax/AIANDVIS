**AI-aided pair (Phase I):** Maximilian Kraus (k12212960), Fabian Spanring (k12209301)

# GenAI reflection: Phase I (midpoint, revised after feedback)

**Team Kangaroo** · ResNet-18 on Fashion-MNIST (10 classes, 10,000 test images).
**Pairs:** AI-aided pair (Maximilian Kraus, Fabian Spanring) and human-only pair (Angelina Das, Adina Bulai).
Both pairs did VIS4AI on the same task and architecture. The AI-aided pair additionally did AI4VIS, using generative AI (Claude Code) for brainstorming, code, interpretation and slides.
**Records:**
- `ai-interactions/interactions_fabian.md`: prompts, decisions, corrections and the refinement of 3 Dec
- `ai-interactions/interactions_max.md`
- `ai-interactions/ai_reflection_fabian.md`, `ai-interactions/ai_reflection_max.md`: the individual notes this file summarises

This file was drafted with AI help from the session logs and the two individual reflections. Statements about Max's work come from his notes and are marked *(Max to confirm)*.

---

## 1 · Workflow: what we did with and without AI

| Step | Fabian | Max |
|---|---|---|
| Course rules, topic and dataset ideas | AI: topic lists and dataset check. Two AI topics replaced after our objection, its dataset advice rejected by the group | no AI: own exploration of topics |
| Choice of model, task and direction | no AI: group decision (Fashion-MNIST + ResNet-18) | no AI: group decision |
| First code: data, model, training | n/a | AI: starter notebook InitialModelAndVis.ipynb (initially included white-box Grad-CAM/t-SNE; stripped down to strict black-box outputs after Max's corrections) |
| Broad black-box analysis | AI: notebook with 31 visualisations and computed takeaways (`Phase1_BlackBox_Visualizations.ipynb`, 94.53 %) | AI: first looks at the data, used to steer the team meeting |
| Understanding errors, choosing what matters | no AI: reading the 31 views and choosing with the partner | no AI: understanding data, model and error behaviour |
| Interactive tool | n/a | AI: 4 design concepts first ("dont code yet, only give ideas"), then Concept 1 ("What-If" Stress-Tester & Occlusion Canvas) implemented in interactiveVisualizer.ipynb and adapted to load a zipped cross-device .pth checkpoint standalone |
| Checking the findings | AI: 4 own claims corrected, 2 extra seeds (started by the AI, not by us) | n/a |
| Slides | AI: V10, V3 and V27 redrawn and texts drafted. No AI: what goes into the video | no AI: insights, discussion, presentation |
| After the feedback (3 Dec) | AI as sparring partner: our claims challenged and tested, see `interactions_fabian.md` §7 | expanded `interactions_max.md` aswell |

**Time (Fabian, from the session logs):**
- The 31-view notebook took one prompt and about 35 minutes, including training and three runs.
- Selecting and checking took another session.
- Most of the human time went into reading, choosing and checking, not into writing code.

> TODO (Max): add your time estimate.

## 2 · What the AI changed

- **Breadth:** far more views than we could have coded by hand in the same time (31 views in eight families: errors, confidence, output space, input space, image attributes, training data, perturbations, training dynamics). Max would not have attempted an interactive component without an LLM *(from his notes)*.
- **Depth:** breadth did not turn into depth on its own. The midpoint deck showed 3 of the AI-aided pair's views with one-line captions. Depth came only when we picked single findings and tested them. Section 7 of `interactions_fabian.md` is the clearest example.
- **Black-box discipline:** When Phase I constraints were not stated upfront, the AI defaulted to white-box methods (Grad-CAM and internal avgpool t-SNE). Once Max enforced the Phase I black-box rule, the refactored code and Fabian's 31-view notebook restricted model access strictly to input-output predict_proba queries.
- **Speed vs. checking cost:** code generation was fast. Every claim, however, had to be checked: 4 claims were corrected on 6 Nov and 3 more were weakened on 3 Dec.

## 3 · Failure patterns we observed

1. **Breadth without prioritisation.** A prompt for "as many visualisations as possible" gives 31 plots of uneven value. The AI does not decide which ones answer our question. Max saw the same: "all over the place without proper guidance on what to visualize" *(his notes)*.
2. **Overclaiming in generated takeaways.** The automatic takeaways read like findings but go beyond the data. Examples:
   - "probably wrong labels" (mostly ambiguous garments)
   - "look-alike matcher" (a 10-NN pixel vote reaches 85.8 % vs. the model's 94.5 %)
   - "fragile errors" (one patch also changes 64–65 % of correct Shirt predictions)
   - "no output-based check can flag them" (confidence still separates camouflaged errors from correct predictions with AUROC 0.84)
3. **Corrections get lost between conversations.** One day after the AI retracted "fragile errors", a new conversation wrote the same phrase into the slide text.
4. **Silent design decisions.** The augmentation of the AI-generated starter code (RandomHorizontalFlip + 2-px RandomCrop) was silently chosen by the AI in Max's initial notebook without an explicit prompt. The human-only pair used horizontal/vertical flips, rotation and translation, resulting in two differently trained models (94.53 % vs. 92.10 %).
5. **Parameter-dependent numbers presented as fixed.** "26.1 % camouflaged" depends on k and the threshold: 14–36 % over 9 settings. The generated text did not say so.
6. **Verification only when the AI volunteered it.** The seed check and the claim corrections were started by the AI. Our prompts asked for output, not for checks.
7. **Captions without method.** We copied takeaways onto slides without the input representation and method, so the reviewers could not tell how the images were embedded (midpoint feedback).

## 4 · Best practices we take from this

- **State the setup first, then generate.** Fix the checkpoint, preprocessing and augmentation in writing, and check generated code against it.
- **Ask for verification in the first prompt:** baselines (e.g. occlusion on correct predictions), seeds, and the sensitivity of every threshold or k.
- **Make the AI argue against each claim before it goes on a slide,** and record the exchange. In the refinement this weakened three claims and produced one robust new finding: camouflaged errors resemble training images of the predicted class (62 % vs. 44 %, p = 3 × 10⁻⁴, stable over all 9 definitions).
- **Keep a corrections list and paste it into every new conversation.**
- **Ask for options before code** (Max's approach for the interactive tool: four concepts, then one implemented).
- **One figure, one caption block:** data → representation → method + parameters → encoding → finding with number → next question.

## 5 · Comparison with the human-only pair (Phase I)

> Numbers of the two pairs come from **two separately trained models** of the same architecture (AI-aided: 94.53 %, 547 errors; human-only: 92.10 %, 790 errors). Agreement between the pairs therefore also shows that a finding holds across training runs.

| | Human-only pair | AI-aided pair |
|---|---|---|
| **Workflow** | Own code in one notebook (Colab): training, evaluation, plots | Generated notebook (31 views) and interactive tool. Human effort went into selecting and checking |
| **Visualisations** | Confusion matrix, PCA and t-SNE of the activations before the classifier (`avgpool`), confidence vs. correctness, confidence histogram, reliability diagram with ECE, table of high-confidence errors | Reordered confusion matrix, error-flow network, t-SNE of the 10-d log-probability outputs, t-SNE of PCA-50 raw pixels, RadViz, perturbations, occlusion, training dynamics, interactive occlusion tool |
| **Black-box rule** | The projection used internal activations, which the feedback flagged for Phase I | Model only reachable through `predict_proba`. Projections of outputs and raw pixels |
| **Shared findings** | Tops (T-shirt, Shirt, Pullover, Coat) and footwear are confused. Many errors are confident (113 of 790 errors ≥ 90 %, 14.3 %) | Same blocks (95.8 % of errors inside them). 118 of 547 errors ≥ 90 % (21.6 %) |
| **Only one pair** | Visual inspection of individual misclassified grayscale thumbnails alongside class probability bars (identifying concrete visual edge cases like patterned/sleeved tops, low-contrast bags, and ankle-height footwear silhouettes), plus explicit domain-grounded visual explanations for why specific classes overlap | Camouflaged errors and their training look-alikes, label ambiguity, attractor classes under perturbation, training dynamics |
| **Confidence in conclusions** | High for major error patterns and structural overlaps (consistently confirmed across the confusion matrix, PCA/t-SNE projections, and manual inspection of misclassified thumbnails); moderate for single-image root causes, as explanations rely on human visual judgment rather than automated perturbation or counterfactual tests | High for aggregate patterns (same hardest classes over 3 seeds). Lower for interpretations: 7 generated claims had to be corrected or weakened |
| **Time** | A few hours spent adapting existing visualisation code from past assignments, running the Colab pipeline, and manually inspecting plots and misclassified samples to write interpretations. | Short generation time. The main cost was reading and checking |

**Overall:** the AI widened the investigation a lot but did not deepen it on its own. Depth came from treating each generated claim as a hypothesis and testing it, with the AI doing the tests and us deciding what holds.
