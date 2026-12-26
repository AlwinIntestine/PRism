# s10 - Optimizers and loss functions on a real PRISM task (PyTorch, not deployed)

**Task.** Predict whether an *outside* contributor's PR (author is not OWNER/MEMBER/COLLABORATOR) gets merged. Inputs are the merge model's inputs: `add_engineered` + `make_preprocessor(svd_components=100)` fitted on train only -> a dense standardised matrix with 142 columns. Split by time (train < 2025-07-01 <= val < 2026-01-01 <= test). Every choice below was made on validation; test was used once, for the single configuration chosen on validation.

| split | rows | merge rate | rows with no repo history |
|---|---|---|---|
| train | 4149 | 0.5980 | 0% |
| val | 1119 | 0.5085 | 0% |
| test | 2329 | 0.4298 | 1% |

The merge rate falls from train to test (distribution shift), so test numbers are expected to be lower than validation numbers.

**Why this script exists.** The syllabus lists seven optimizers and several losses. scikit-learn's `MLPClassifier` only offers SGD (with momentum) and Adam, so this one script uses PyTorch (`torch.optim.SGD`, `Adagrad`, `RMSprop`, `Adadelta`, `Adam`) to compare them fairly. The network is a multilayer perceptron with one hidden layer (32 ReLU units) and one output score f(x). This network is **not deployed**; the deployed merge model comes from s9.

## Backpropagation in plain words

For each mini-batch the network computes its outputs (forward pass), the loss compares them with the true labels, and `loss.backward()` asks PyTorch's autograd to compute, for every weight, how much the loss would change if that weight changed a little (the gradient). It does this with the chain rule, starting at the loss and going backwards layer by layer: output layer first, then the ReLU, then the hidden layer - each layer reuses the gradient already computed for the layer above it. `optimizer.step()` then moves every weight a small step against its gradient. The optimizers below differ only in *how* they turn gradients into steps.

## Baselines (validation)

| baseline | val AUC | val log loss |
|---|---|---|
| majority (train merge rate) | 0.5000 | 0.7094 |
| repo outsider merge rate | 0.6013 | 0.8709 |
| good-first-issue label | 0.4867 | - |

The majority baseline predicts the training merge rate for everyone (AUC 0.5 by definition); its log loss is the bar a model must get under to be giving any useful probabilities.

## Experiment 1 - optimizers

Same network, same initial weights (seed 42), same shuffling order, 30 epochs, loss = binary cross-entropy (`BCEWithLogitsLoss`). Batch size 64 except true SGD (batch 1). Each optimizer got a 3-value learning-rate grid around a commonly used value (PyTorch defaults: Adagrad 0.01, Adadelta 1.0, Adam 0.001; RMSprop 0.001 is the Keras default; plain SGD has no default, so 0.1 for mini-batch, 0.01 with momentum, 0.003 for batch 1) and the value with the lowest validation loss after the last epoch was kept.

| optimizer | lr grid | chosen lr | final train loss | final val loss | best val loss (epoch) | val AUC | seconds |
|---|---|---|---|---|---|---|---|
| SGD (batch 1) | 0.001, 0.003, 0.01 | 0.001 | 0.5375 | 0.6637 | 0.6481 (7) | 0.6817 | 75.0 |
| Mini-batch SGD | 0.03, 0.1, 0.3 | 0.03 | 0.5553 | 0.6557 | 0.6507 (8) | 0.6854 | 3.6 |
| SGD + momentum | 0.003, 0.01, 0.03 | 0.003 | 0.5555 | 0.6573 | 0.6507 (7) | 0.6853 | 3.1 |
| Adagrad | 0.003, 0.01, 0.03 | 0.003 | 0.5648 | 0.6552 | 0.6483 (7) | 0.6802 | 4.9 |
| RMSprop | 0.0003, 0.001, 0.003 | 0.0003 | 0.5421 | 0.6582 | 0.6484 (4) | 0.6854 | 5.3 |
| Adadelta | 0.3, 1.0, 3.0 | 0.3 | 0.5222 | 0.6643 | 0.6498 (2) | 0.6885 | 6.0 |
| Adam | 0.0003, 0.001, 0.003 | 0.0003 | 0.5404 | 0.6586 | 0.6485 (6) | 0.6864 | 5.5 |

**Every optimizer picked the smallest learning rate in its grid.** So the grid edge was hit: a still smaller rate might be better, and with a fixed 30 epochs the comparison largely rewards the run that overfits least, not the optimizer that learns best.

All val AUCs lie between 0.680 and 0.689 (spread 0.008). That is within the chance variation of one 1119-row validation split (about +/-0.02), so the optimizers end up roughly equal here - what differs is the shape of the curves.

Note: batch-1 SGD was trained on a fixed random subsample of 2000 training rows to keep the runtime down (one Python step per row; the machine is shared). It therefore saw fewer rows than the others (2000 of 4149), so its row in the table is not a perfectly fair comparison - it shows how batch-1 updates behave, not which optimizer is best.

![optimizer loss curves](figures/s10_optimizer_curves.png)

**What each optimizer does** (g = gradient, w = weight, lr = learning rate):

- **SGD, batch 1 (stochastic gradient descent):** `w -= lr * g` after *every single example*. Very noisy steps, many of them per epoch; the noise can help escape bad spots but makes the loss jumpy and it is slow in Python.
- **Mini-batch SGD:** the same rule, but g is the average gradient over 64 examples - less noise, far fewer steps, and vectorised maths makes each step cheap.
- **Momentum (0.9):** keeps a running 'velocity' `v = 0.9*v + g` and steps `w -= lr * v`, so consistent directions build up speed and zig-zags cancel out.
- **Adagrad:** divides each weight's step by the square root of the *sum of all its past squared gradients*; rarely-updated weights get big steps, but the effective learning rate only ever shrinks, so training can stall.
- **RMSprop:** like Adagrad but uses a *moving average* of squared gradients instead of the full sum, so the step size does not shrink to zero.
- **Adadelta:** also a moving average of squared gradients, and it additionally scales the step by a moving average of past *updates*, so it needs almost no learning-rate tuning (lr=1.0 is the standard value).
- **Adam:** momentum (moving average of g) + RMSprop (moving average of g^2) with a bias correction for the first steps. It is the usual default because it works well with little tuning.

## Experiment 2 - loss functions (same network, Adam, lr 0.001)

| loss | final train loss (own units) | val AUC | val log loss of sigmoid(f) | val Brier |
|---|---|---|---|---|
| binary cross-entropy | 0.4718 | 0.6873 | 0.6864 | 0.2369 |
| hinge, targets +/-1: mean(max(0, 1 - y*f(x))) | 0.5299 | 0.6817 | 0.6702 | 0.2355 |
| MSE on sigmoid(f) | 0.1539 | 0.6848 | 0.6883 | 0.2372 |

AUC only measures ranking, so all three losses can be compared on it. Log loss and Brier measure probabilities: the hinge model's sigmoid(f) is not meant to be a probability (hinge only cares that y*f(x) > 1, i.e. the right side of the margin), so its log loss is shown only for comparison.

**Why binary cross-entropy is the natural choice.** If the model says P(merged) = p, the likelihood of one observed label y is p^y (1-p)^(1-y). Minimising the average of -log of that (the BCE) is exactly **maximum likelihood** for a Bernoulli model. Its minimiser is the true probability, so the outputs are probabilities we can multiply with the other parts of the final PRISM score. Hinge gives a margin score, not a probability. In theory MSE on a sigmoid gives weak gradients when the prediction is confidently wrong (the sigmoid is flat there), so it can learn more slowly; BCE's gradient there is large.

**What the numbers actually show.** The three losses give almost the same val AUC (0.682-0.687), so on this data the choice of loss hardly changes the ranking; the case for BCE is the probability argument above, not a measured win. 

## Single-layer perceptron (reference)

No hidden layer: one linear unit + sigmoid, trained by Adam on BCE - this is logistic regression fitted by gradient descent. Val AUC **0.6780**, val log loss 0.6616 (MLP-32 with Adam: AUC 0.6864, log loss 0.6586).

## Overfitting and early stopping

| run | epochs run | final train loss | final val loss | best val loss (epoch) | val AUC |
|---|---|---|---|---|---|
| 256 units, 100 epochs | 100 | 0.0622 | 1.3530 | 0.6542 (1) | 0.6539 |
| 256 units, early stopping (patience 10, best weights restored) | 11 | 0.4638 | 0.6930 | 0.6542 (1) | 0.6731 |

With many more weights than examples, the training loss keeps falling while the validation loss bottoms out and then rises: the network is memorising the training rows. This is how overfitting is *detected* (train vs validation curves). Early stopping watches the validation loss and keeps the weights from its best epoch. (The 'final' row values of the early-stopping run are at the epoch training stopped; the AUC is for the restored best weights.)

![overfitting](figures/s10_overfitting.png)

## Chosen configuration and test result

Validation AUC of every candidate:

| candidate | val AUC | val log loss |
|---|---|---|
| MLP-32 SGD (batch 1) (lr 0.001) | 0.6817 | 0.6637 |
| MLP-32 Mini-batch SGD (lr 0.03) | 0.6854 | 0.6557 |
| MLP-32 SGD + momentum (lr 0.003) | 0.6853 | 0.6573 |
| MLP-32 Adagrad (lr 0.003) | 0.6802 | 0.6552 |
| MLP-32 RMSprop (lr 0.0003) | 0.6854 | 0.6582 |
| MLP-32 Adadelta (lr 0.3) | 0.6885 | 0.6643 |
| MLP-32 Adam (lr 0.0003) | 0.6864 | 0.6586 |
| MLP-32 Adam, hinge loss | 0.6817 | 0.6702 |
| MLP-32 Adam, mse loss | 0.6848 | 0.6883 |
| Single-layer perceptron, Adam | 0.6780 | 0.6616 |
| MLP-256 Adam, early stopping | 0.6731 | 0.6542 |
| MLP-256 Adam, 100 epochs | 0.6539 | 1.3530 |

**Chosen on validation:** MLP-32 Adadelta (lr 0.3) - highest validation AUC among runs trained with binary cross-entropy (hinge/MSE runs were excluded because their outputs are not probabilities); ties go to the smaller network. It was refitted (preprocessing and network, 30 epochs) on train+val and evaluated once on test.

The chosen network beats the single-layer perceptron (logistic regression) on validation by +0.010 AUC (0.6885 vs 0.6780). That is within the +/-0.02 noise of one validation split, so the hidden layer is not clearly worth it here.

| test | AUC | log loss | Brier |
|---|---|---|---|
| chosen network | 0.6930 | 0.6467 | 0.2259 |
| baseline: majority (train merge rate) | 0.5000 | 0.7281 | 0.2673 |
| baseline: repo outsider merge rate | 0.5711 | 0.9440 | 0.3419 |
| baseline: good-first-issue label | 0.4808 | - | - |

Accuracy at threshold 0.5: 0.6509; confusion matrix [[TN, FP], [FN, TP]] = [[857, 471], [342, 659]]. For context, always guessing 'merged' (the training majority) scores 0.4298 and always guessing 'not merged' scores 0.5702 on test.

The network's test log loss is below the majority baseline's, so its probabilities carry real information. Note that the merge rate changes between splits (see the row-count table), which hurts probability quality on later data.

## Ablations of the chosen configuration (validation)

| inputs | val AUC | val log loss |
|---|---|---|
| without text | 0.6877 | 0.6716 |
| without repo features | 0.6691 | 0.6557 |
| all features (chosen) | 0.6885 | 0.6643 |

- Removing text hardly changes validation AUC (0.6877 vs 0.6885).

- Removing repo features lowers validation AUC (0.6691 vs 0.6885).

A single validation split of 1119 rows moves by about +/-0.02 AUC by chance, so small differences here are not evidence either way.

## Comparison with the deployed merge model (s9)

s9 is the deployed model; its report entries are copied into the json under `s9_merge_reference`. Both scripts use the same population (outside contributors) and the same time split; s9's numbers below are at threshold 0.5 (AUC and log loss do not depend on the threshold). Differences of about 0.02 AUC are within noise.

| model | val AUC | val log loss | test AUC | test log loss |
|---|---|---|---|---|
| s9 deployed: logreg_l2 C=1.0 + chi2 k=5000 (val n=1119) | 0.6889 | 0.6399 | 0.6865 | 0.6274 |
| s10 chosen: MLP-32 Adadelta (lr 0.3) | 0.6885 | 0.6643 | 0.6930 | 0.6467 |

## Honest caveats

- The differences between optimizers on a dataset this size are small and partly noise: one seed, one split. The curves show *how* they train (speed, smoothness) more reliably than which ends up best.
- The learning-rate grid is tiny (3 values); a worse optimizer might look better with more tuning.
- Several runs reach their best validation loss well before the last epoch and then get worse (look at the 'best val loss (epoch)' column), so picking the learning rate by the val loss *after the last epoch* tends to favour the smallest learning rate - partly a contest of which run overfits least in the fixed number of epochs. Early stopping or weight decay would be the fix in a real model.
- This is a side study for the syllabus; the network is not deployed.

## Syllabus topics covered (and where)

- **Optimizers:** stochastic gradient descent (batch 1), mini-batch gradient descent, momentum, Adagrad, RMSprop, Adadelta, Adam - `make_optimizer()` and `train()` in `pipeline/s10_optimizers.py`.
- **Loss functions:** binary cross-entropy, hinge, MSE - `loss_value()`; log loss / Brier as metrics in `score_metrics()`.
- **Neural networks:** perceptron (single layer) and multilayer perceptron - `make_net()`; backpropagation - `loss.backward()` inside `train()`.
- **Maximum likelihood:** BCE = Bernoulli negative log-likelihood (Experiment 2 discussion).
- **Overfitting and how to detect it; early stopping:** `train(..., early_stop_patience=10)`, overfitting figure.
- **Data preprocessing:** scaling, imputation, TF-IDF + SVD (dimensionality reduction) via `make_preprocessor`; time-based train/validation/test split.
- **Evaluation:** ROC AUC, confusion matrix, baselines - `score_metrics()`, `baselines()`.

Runtime: 404.6 s.