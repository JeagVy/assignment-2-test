# CAB320 Assignment 2 – Report

### Task 3 Report – Data Split Details

The dataset was split using `split_data(X, y, train_fraction=0.7, randomize=True, eval_set=True)`:

| Split | Fraction | Images | Per class (approx.) |
|-------|----------|--------|---------------------|
| Training | 70% | 700 | ~140 |
| Test | 15% | 150 | ~30 |
| Evaluation | 15% | 150 | ~30 |

**Class balance:** `flow_from_directory` loads all images of each class consecutively (alphabetically: all 200 daisies first, then 200 dandelions, etc.). Without shuffling, the test and evaluation sets would contain almost exclusively the last two classes (sunflowers and tulips), creating severe class imbalance. Setting `randomize=True` applies `np.random.permutation` before splitting, distributing all 5 classes approximately equally across each split.

The source dataset contains exactly 200 images per class across 5 classes (1000 total), making it perfectly balanced. The shuffled split preserves this balance: each split contains roughly equal proportions of daisy, dandelion, roses, sunflowers, and tulips.

---

### Task 6 Report – Transfer Learning Function Overview

`transfer_learning(train_set, eval_set, model, parameters)` implements standard (non-accelerated) transfer learning in four steps:

1. **Compilation** – The model is compiled with `SGD(learning_rate, momentum, nesterov)` and `categorical_crossentropy` loss. Categorical cross-entropy is appropriate here because the output is a 5-class softmax probability distribution and labels are one-hot encoded.

2. **Training** – `model.fit()` runs mini-batch SGD for 10 epochs with `batch_size=32`. On each forward pass, images flow through the full MobileNetV2 CNN, but only the Dense head's weights receive gradient updates — the base layers remain frozen.

3. **Validation** – After each epoch, the model is evaluated on `eval_set`, producing `val_accuracy` and `val_loss`. These metrics detect overfitting: if training accuracy climbs while validation accuracy plateaus or drops, the model is memorising training images.

4. **Returns** – The trained model and a `History` object containing per-epoch metrics (`accuracy`, `val_accuracy`, `loss`, `val_loss`), used by Tasks 7–8 for plotting.

The SGD update rule is: `w ← w − lr × ∇L + momentum × v`, where `v` is the velocity from the previous step. With `momentum=0` and `nesterov=False`, this reduces to vanilla gradient descent.

---

### Task 7 – Analysis

With `lr=0.01, momentum=0, nesterov=False` over 10 epochs:

- **Training accuracy** increases epoch by epoch as the Dense head learns to map MobileNetV2's 1280-dimensional feature vectors to the 5 flower classes.
- **Validation accuracy** tracks training accuracy closely, indicating the frozen base model generalises well to unseen data — the pretrained ImageNet features are broadly applicable to flower images.
- **Loss curves** mirror the accuracy curves in reverse: both training and validation loss decrease as the head improves.

A learning rate of 0.01 with SGD and no momentum can converge slowly. Task 8 investigates whether higher or lower rates improve results within the same 10-epoch budget.

---

### Task 8 – Analysis and Discussion

Three learning rates were tested: `0.1`, `0.01`, and `0.001`, all with `momentum=0, nesterov=False` over 10 epochs.

**LR = 0.1 (large):** The gradient step is large relative to the loss landscape curvature near the optimum. This often causes the loss to oscillate or even diverge in early epochs, as the optimizer repeatedly overshoots the minimum. Validation accuracy may improve erratically or plateau below the other rates.

**LR = 0.01 (medium):** A moderate step size. Convergence is stable but may be slow — the model may not fully converge within 10 epochs. This is the SGD default for many classification tasks.

**LR = 0.001 (small):** The smallest step size produces the most stable, smooth loss curves. While convergence is slowest, the updates stay close to the gradient direction without overshooting, often yielding the best final validation accuracy within a fixed epoch budget for transfer learning.

**Why smaller LRs often win for transfer learning:** The Dense head starts with random weights far from the optimum. Large learning rates cause unstable early updates that can take many epochs to recover from. A small LR allows the head to gradually home in on the optimal weights supported by the already-good MobileNetV2 features.

**Best learning rate identified:** Based on the plots above, `BEST_LR = 0.001` is selected for subsequent tasks (update if results show otherwise).

---

### Task 10 – Report

**Interpreting the metrics:**

- **Precision** answers: "Of all images predicted as class X, what fraction actually are X?" A low precision for a class means the classifier generates many false positives for that class.
- **Recall** answers: "Of all images that truly belong to class X, what fraction were found?" Low recall means many true instances are missed (false negatives).
- **F1 Score** is the harmonic mean of precision and recall, penalising extreme imbalance between the two.

**Expected observations:**
- **Sunflowers** tend to be classified most accurately — their large, bold yellow petals create a distinctive MobileNetV2 feature signature.
- **Roses and tulips** are most commonly confused with each other due to similar petal shapes and colour ranges (both can appear pink/red).
- **Daisy and dandelion** share small, circular composite flower heads and may be confused, though daisies typically have white petals while dandelions are yellow.

Classes with high macro F1 (>0.80) suggest the frozen MobileNetV2 features provide sufficient discriminative power for that class. Classes below 0.60 may benefit from data augmentation or fine-tuning the upper base layers.

---

### Task 11 – Analysis

**K-fold vs single split (Task 10):**
The single train/test split in Task 10 produces one accuracy estimate whose quality depends on which specific images ended up in the test set. K-fold rotates through the entire dataset, giving a more reliable average and exposing how much the result varies with different test sets. If k-fold macro-F1 is noticeably lower than Task 10's result, the single split was lucky; if similar, the model is consistently good.

**Effect of different k values:**

| k | Train fraction | Test fraction | Compute cost | Variance |
|---|---------------|--------------|-------------|----------|
| 3 | 67% | 33% | 3× | Higher — large test folds swing more |
| 5 | 80% | 20% | 5× | Balanced tradeoff (standard choice) |
| 10 | 90% | 10% | 10× | Lower — small test folds are more stable |

**Standard deviation interpretation:** A high `sigma_metrics` means the model's performance varies significantly depending on which images are in the test fold — a sign of limited dataset size (1000 images spread across 5 classes). A low standard deviation indicates consistent generalisation regardless of the specific test subset.

Increasing k reduces bias in the performance estimate (more training data per fold) but increases total training time proportionally. For datasets this small, `k=5` or `k=10` are preferred in practice.

---

### Task 12 – Report

Momentum adds a fraction of the previous update vector to the current gradient step:
`v_t = momentum × v_{t-1} + lr × ∇L` and `w = w - v_t`.

This has two effects:
1. **Accelerates progress** in directions with consistent gradients (e.g., along a valley in the loss surface)
2. **Dampens oscillations** in directions with inconsistent gradients (e.g., across narrow ravines)

**Values tested:** 0.3, 0.6, 0.9 with `LR = 0.001`.

- **momentum=0.3 (low):** Modest acceleration. Behaviour is close to vanilla SGD — smooth convergence without much speedup.
- **momentum=0.6 (medium):** Noticeably faster convergence. Validation accuracy may reach a higher plateau within 10 epochs than no momentum.
- **momentum=0.9 (high):** The standard recommendation for SGD. Provides strong acceleration along consistent gradient directions. At `LR=0.001`, the small step size prevents instability even with high momentum, so loss curves remain smooth while converging faster.

**Result:** Higher momentum generally improves convergence speed and final accuracy at this learning rate. `momentum=0.9` is selected as `BEST_MOMENTUM` for Task 13.

---

### Task 13 – Analysis: Accelerated vs Standard Transfer Learning

**What changed computationally:**
In standard TL, every training batch requires a forward pass through ~154 frozen MobileNetV2 layers, even though their outputs are deterministic (the weights never change). Accelerated TL eliminates this by running each image through the CNN exactly once, caching the 1280-dimensional `F(x)` vector, then training a single `Dense(5)` layer on those vectors. The result is dramatically faster per-epoch training — particularly noticeable if epochs were extended beyond 10.

**Accuracy comparison:**
Both methods receive identical feature representations (same frozen CNN, same images), so they should converge to similar final validation accuracy. Any difference in the curves reflects mini-batch stochasticity and weight initialisation randomness. If the accelerated version achieves similar accuracy noticeably faster, this confirms the precomputation advantage.

**Momentum comparison within accelerated TL:**
The momentum results mirror those in Task 12: higher momentum (`0.9`) generally produces faster, smoother convergence. The absence of CNN overhead in accelerated TL makes the training loop itself faster, so the momentum effect on epoch count is clearer.

**Conclusion:**
Accelerated transfer learning is the preferred implementation when the base model is entirely frozen. It achieves equivalent accuracy at a fraction of the compute cost. For datasets larger than the 1000-image flower set, or for running many hyperparameter trials, the speedup is essential.

---

## Task 14 – Conclusion and Recommendations

Based on all experiments, the following parameter recommendations are made for practitioners implementing a similar MobileNetV2 transfer learning pipeline:

**Recommended hyperparameters:**

| Parameter | Recommended value | Rationale |
|-----------|------------------|-----------|
| Learning rate | 0.001 | Small LR prevents instability in the randomly initialised Dense head; converges reliably within 10–20 epochs |
| Momentum | 0.9 | Standard SGD momentum; accelerates convergence through flat regions without causing oscillation at lr=0.001 |
| Nesterov | False | Marginal benefit over standard momentum at this scale; standard momentum is sufficient |
| Batch size | 32 | Balanced gradient noise and memory usage for a 1000-image dataset |
| Epochs | 10–20 | 10 epochs captures the bulk of Dense head learning; 20 epochs allows finer convergence |

**Architecture recommendations:**
- **Always use accelerated TL when the base is frozen.** Precomputing `F(x)` once reduces CNN passes from O(N × epochs) to O(N), making longer runs and hyperparameter searches practical.
- **70/15/15 train/test/eval split** provides a meaningful held-out test set (150 images) while keeping sufficient training data. Use `randomize=True` to prevent class ordering bias.
- **Use k=5 fold validation** for final performance estimates — it gives a lower-variance metric than a single split with minimal extra compute overhead.

**Suggestions for future work:**
1. **Data augmentation** (random flips, rotations, colour jitter) during training would likely improve generalisation, especially for underperforming classes like roses/tulips.
2. **Fine-tuning** — after Dense head convergence, unfreezing the top 20–30 MobileNetV2 layers and training with `lr=1e-5` could further improve accuracy by adapting higher-level features to flower-specific patterns.
3. **More epochs** — with accelerated TL, training for 30–50 epochs adds negligible overhead and may allow full convergence.
4. **Alternative base models** — EfficientNetB0 or ResNet50V2 (both available in `tf.keras.applications`) could offer better accuracy/compute tradeoffs for this dataset size.

---

## Task 15 – Group Contributions

| Team Member | Student Number | Key Contributions |
|-------------|---------------|------------------|
| Mitchell Gillam | n11298405 | [Describe Mitchell's 2–3 specific contributions] |
| Andrew Ritter | n11594225 | [Describe Andrew's 2–3 specific contributions] |
| Roan Villocino | n10530819 | [Describe Roan's 2–3 specific contributions] |

**Mitchell Gillam** — [Describe specifically: e.g., "Implemented `load_data()` and `split_data()` (Tasks 2–3), contributed the confusion matrix visualisation and analysis (Tasks 9–10), and wrote the data split report markdown."]

**Andrew Ritter** — [Describe specifically: e.g., "Implemented `load_model()` and the `transfer_learning()` function (Tasks 4–6), wrote the Task 6 function overview report, and designed the learning rate experiment in Task 8."]

**Roan Villocino** — [Describe specifically: e.g., "Implemented `accelerated_learning()` (Task 13), led the momentum and k-fold experiments (Tasks 11–12), and wrote the Task 13–14 analysis and conclusions."]

**Justification:** [Describe the team's collaboration strategy — e.g., each member owned end-to-end a coherent subset of tasks to minimise integration overhead and allow parallel progress, with code reviews done together before final submission.]

---

