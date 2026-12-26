# Merge likelihood (step 9): P(merged | a PR is submitted)

Script: `pipeline/s9_merge.py` | model: `models/merge.joblib` | numbers: `reports/s9_merge.json`

## What the model answers

The dataset only contains issues that **received a pull request**, so this model answers *"if someone submits a PR for this issue, how likely is it to be merged?"*. It cannot say whether an issue will attract a PR at all. The main model is trained and tested on PRs by **outside contributors** (author is not OWNER/MEMBER/COLLABORATOR), because PRISM recommends issues to outsiders and maintainers' own PRs are merged most of the time. Label: `merged` (1 = merged, 0 = closed without merge). Split by time (train < 2025-07-01 <= val < 2026-01-01 <= test).

## Rows and merge rate per split (distribution shift)

| population | train n | train merged | val n | val merged | test n | test merged |
|---|---|---|---|---|---|---|
| outsider | 4149 | 59.8% | 1119 | 50.8% | 2329 | 43.0% |
| all | 6768 | 68.3% | 1769 | 62.2% | 3331 | 54.3% |
| insider | 2619 | 81.7% | 650 | 81.8% | 1002 | 80.6% |

The outsider merge rate falls from 59.8% (train) to 50.8% (val) and 43.0% (test). This is a real distribution shift (prior / label shift): later PRs are merged less often. Part of it is probably real (more drive-by PRs, busier maintainers), part is a collection artefact (the most recent PRs that were closed quickly are more often rejections; slow merges of recent PRs may still be open and so are missing). A model trained on the past tends to be **over-optimistic on the future**. On test the shipped model's average prediction is 0.450 against a real rate of 0.430 (too high). AUC (ranking) is not affected by a shift in the base rate, but calibration and the threshold are. See `reports/figures/s9_merge_merge_rate_by_quarter.png`. Outsider merge rate per quarter (quarters with >= 20 PRs): 2023Q1 51% (n=194), 2023Q2 65% (n=609), 2023Q3 53% (n=195), 2023Q4 64% (n=607), 2024Q1 48% (n=186), 2024Q2 66% (n=608), 2024Q3 46% (n=157), 2024Q4 59% (n=683), 2025Q1 44% (n=187), 2025Q2 61% (n=723), 2025Q3 45% (n=177), 2025Q4 52% (n=942), 2026Q1 31% (n=372), 2026Q2 46% (n=1718), 2026Q3 38% (n=239). Quarter-to-quarter jumps are partly a collection artefact (each repo's linked PRs were capped and spread over time windows), so small differences between splits should not be over-read.

Share of outsider rows with no usable repo history (< 5 PRs in the year before t): train 0%, val 0%, test 1%; 277 of 277 repos have repo statistics (missing ones are median-imputed with a missing-indicator column).

Note: 'not merged' is the minority class in training (40% of rows) but, because of the drift, it is 57% of the test rows. We still report its recall and F1.

## Baselines and candidates on validation (trained on train)

Main metric: ROC AUC (probability that a random merged PR gets a higher score than a random not-merged one; 0.5 = guessing). Threshold metrics use 0.5 (0 for the Perceptron's decision function); 'not merged' recall/F1 is for the minority class.

| model | val AUC | log loss | Brier | accuracy | bal. acc. | F1 not merged | recall not merged |
|---|---|---|---|---|---|---|---|
| baseline: majority | 0.500 | 0.709 | 0.258 | 0.508 | 0.500 | 0.000 | 0.000 |
| baseline: gfi_label | 0.487 | n/a | n/a | 0.480 | 0.487 | 0.627 | 0.889 |
| baseline: repo_outsider_rate | 0.601 | 0.871 | 0.310 | 0.537 | 0.530 | 0.222 | 0.135 |
| baseline: repo_logreg | 0.621 | 0.691 | 0.248 | 0.576 | 0.573 | 0.451 | 0.355 |
| hist_gb leaves=15 | 0.690 | 0.671 | 0.236 | 0.616 | 0.613 | 0.544 | 0.467 |
| linear_svc C=0.1 | 0.684 | 0.650 | 0.229 | 0.613 | 0.611 | 0.558 | 0.496 |
| logreg_l2 C=1.0 | 0.684 | 0.661 | 0.233 | 0.613 | 0.611 | 0.560 | 0.500 |
| adaboost lr=0.5 | 0.683 | 0.657 | 0.232 | 0.614 | 0.612 | 0.548 | 0.476 |
| random_forest leaf=5 | 0.683 | 0.658 | 0.233 | 0.619 | 0.616 | 0.535 | 0.445 |
| bagging trees | 0.681 | 0.675 | 0.237 | 0.618 | 0.616 | 0.567 | 0.509 |
| logreg_l1 C=0.3 | 0.681 | 0.658 | 0.232 | 0.618 | 0.616 | 0.561 | 0.496 |
| knn k=150 | 0.675 | 0.653 | 0.231 | 0.607 | 0.604 | 0.513 | 0.422 |
| mlp alpha=0.001 | 0.675 | 0.670 | 0.237 | 0.619 | 0.617 | 0.556 | 0.485 |
| decision_tree depth=6 | 0.664 | 0.898 | 0.241 | 0.634 | 0.635 | 0.633 | 0.640 |
| gaussian_nb | 0.649 | 7.025 | 0.508 | 0.492 | 0.500 | 0.657 | 0.993 |
| perceptron alpha=0.0001 | 0.596 | n/a | n/a | 0.562 | 0.562 | 0.542 | 0.527 |
| complement_nb alpha=0.3 | 0.596 | 0.737 | 0.261 | 0.564 | 0.560 | 0.408 | 0.305 |

(Best setting per family shown; every grid point is in the JSON under `candidates_val`.)

**Feature selection** (SelectKBest with chi-square on the TF-IDF block, L2 logistic regression): k=500: 0.683, k=2000: 0.687, k=5000: 0.689 val AUC.

**Dimensionality reduction** (TruncatedSVD size for the best SVD-based model, `hist_gb leaves=15`): k=50: 0.678, k=100: 0.690, k=300: 0.681 val AUC.

**Chosen:** `logreg_l2 C=1.0 + chi2 k=5000` (chi2 features) - logistic regression is within 0.01 val AUC of the best model (hist_gb leaves=15, 0.690 vs 0.689); we prefer it because it is calibrated, interpretable and the validation set is too small to separate them.

## Imbalanced data (chosen model, validation)

| handling | val AUC | log loss | Brier | mean predicted | bal. acc. @0.5 | recall not merged @0.5 |
|---|---|---|---|---|---|---|
| none | 0.689 | 0.654 | 0.230 | 0.584 | 0.621 | 0.485 |
| balanced | 0.689 | 0.640 | 0.224 | 0.508 | 0.633 | 0.655 |
| over | 0.687 | 0.641 | 0.225 | 0.517 | 0.630 | 0.644 |
| under | 0.683 | 0.646 | 0.226 | 0.496 | 0.649 | 0.700 |

Chosen handling: **balanced** (lowest validation log loss (AUC hardly changes; log loss also rewards calibration)). AUC only looks at the ranking, so resampling barely moves it; what resampling changes is the *level* of the probabilities (and so the best threshold). PRISM multiplies P(merged) with the fit and availability scores, so the probability itself should be honest (calibrated) - that is why log loss, not AUC, decides here. Over-/under-sampling is done with numpy on the training rows only; val and test are never resampled. Caution: balancing the classes pushes the average prediction towards 0.5; because the merge rate changes over time (val 50.8% vs train 59.8%), part of the log-loss gain of a balancing method can come from that shift rather than from the imbalance itself.

## Final result on test (refit on train+val, evaluated once)

Threshold 0.584 = the one that maximised balanced accuracy on validation.

| model | test AUC (95% CI) | log loss | Brier | accuracy | bal. acc. | F1 not merged | recall not merged |
|---|---|---|---|---|---|---|---|
| **chosen** (thr 0.58) | **0.686** [0.662, 0.707] | 0.627 | 0.218 | 0.674 | 0.642 | 0.752 | 0.867 |
| chosen (thr 0.50) | 0.686 | 0.627 | 0.218 | 0.662 | 0.646 | 0.719 | 0.758 |
| baseline: majority | 0.500 [0.500, 0.500] | 0.728 | 0.267 | 0.430 | 0.500 | 0.000 | 0.000 |
| baseline: gfi_label | 0.481 [0.471, 0.492] | n/a | n/a | 0.541 | 0.481 | 0.692 | 0.907 |
| baseline: repo_outsider_rate | 0.571 [0.547, 0.593] | 0.944 | 0.342 | 0.450 | 0.504 | 0.199 | 0.120 |
| baseline: repo_logreg | 0.598 [0.573, 0.620] | 0.710 | 0.256 | 0.550 | 0.564 | 0.539 | 0.462 |

Validation AUC of the chosen model (trained on train only): 0.689.

**Does the model beat the baselines?** (paired bootstrap over test rows, 1000 resamples)

- vs **majority**: AUC gain +0.186 (95% CI [+0.162, +0.207]) - the model beats it (the 95% interval of the AUC gain is above 0).
- vs **gfi_label**: AUC gain +0.206 (95% CI [+0.180, +0.229]) - the model beats it (the 95% interval of the AUC gain is above 0).
- vs **repo_outsider_rate**: AUC gain +0.115 (95% CI [+0.088, +0.142]) - the model beats it (the 95% interval of the AUC gain is above 0).
- vs **repo_logreg**: AUC gain +0.088 (95% CI [+0.072, +0.106]) - the model beats it (the 95% interval of the AUC gain is above 0).

**What it means.** Test AUC 0.686 is modest: a random merged PR gets a higher score than a random rejected one 69% of the time (50% = coin flip). Validation AUC was 0.689; the change on test (-0.002) is most likely a mix of drift (the future differs from the past) and optimism from picking the best of ~45 configurations on a small val set (the winner's val score is biased upwards). Whether an outsider's PR gets merged depends a lot on things we cannot see before the PR exists (the quality of the PR, whether a maintainer was already fixing it). In PRISM, P(merged) should therefore be a gentle re-ranking factor, not a hard filter.


Calibration on test: mean predicted P(merged) 0.450 vs real merge rate 0.430 (see the reliability curve). Note: with class_weight='balanced' or resampling the average prediction is pulled towards 0.5 on purpose, so a small gap here partly reflects that choice offsetting the downward drift, not a guarantee of calibration on future data.

## Ablations (chosen model; val = trained on train, test = trained on train+val)

| variant | val AUC | test AUC |
|---|---|---|
| all | 0.689 | 0.686 |
| -text | 0.682 | 0.688 |
| -repo | 0.694 | 0.687 |
| -issue | 0.689 | 0.686 |
| -author | 0.646 | 0.603 |
| text only | 0.623 | 0.541 |
| repo only | 0.621 | 0.598 |
| +cluster | 0.690 | 0.687 |

Removing a group and watching AUC fall shows how much it contributes. The largest test drop comes from removing **author** (test AUC falls by 0.084). Differences below ~0.02 are within noise for a test set of this size.

Removing **text**, **repo** did not lower test AUC: on test it adds nothing measurable here (val and test can disagree; both are small).

Repo cluster (one-hot, from `prism.clustering.assign_repo_cluster` on each row's as-of-t stats): val AUC 0.690 with it vs 0.689 without. Rule (fixed before looking at test): keep it only if it adds more than 0.005 val AUC -> **not used** in the shipped model.

## Same pipeline on ALL PRs (insiders included), for comparison

| | AUC | log loss | merge rate |
|---|---|---|---|
| all PRs, val | 0.737 | 0.599 | 0.622 |
| all PRs, test | 0.755 | 0.592 | 0.543 |
| all PRs, test, baseline majority | 0.500 | 0.724 | |
| all PRs, test, baseline gfi_label | 0.478 | n/a | |
| all PRs, test, baseline repo_outsider_rate | 0.528 | 0.845 | |
| all PRs, test, baseline repo_logreg | 0.598 | 0.714 | |
| all-PR model scored on outsider test only | 0.682 | 0.635 | 0.430 |

`author_insider` alone gives test AUC 0.660 on all PRs: much of the 'all PRs' AUC comes from simply knowing whether the author is a maintainer, which is useless for an outside contributor choosing an issue. That is why the shipped model is the outsider one.

## Most informative inputs (logistic regression weights)

Towards merged: `is dev`, `docs`, `log_author_prior_merged_in_repo`, `does not`, `translator`, `wandb`, `clicking`, `tasks`.

Towards not merged: `we can`, `hide`, `world`, `possible`, `node`, `improve`, `option`, `copy`.

(Weights on standardised numbers / TF-IDF words; correlation, not cause. Words that name one project, e.g. a library name, mostly act as a stand-in for 'which repository' rather than for the issue content.)

## Honest caveats

- Selection bias: only issues that got a PR are in the data; the per-repo collection cap (max 50 merged + 50 unmerged linked PRs) also makes the overall merge rate differ from GitHub as a whole.
- Label noise: 'not merged' includes PRs closed because someone else's PR won, PRs superseded by a maintainer's commit, and abandoned drafts - not only rejections.
- Distribution shift: merge rates fall over time, so probabilities trained on the past are too high for the future; the threshold chosen on val may not be optimal on test.
- The validation set is small, so differences of ~0.02 AUC between candidates are noise; we prefer the simpler, calibrated model when results are close.
- The threshold was chosen with a model trained on train only, then reused for the model refit on train+val (standard practice, slightly mismatched).
- Repo clustering: cluster model found (2 clusters + unknown).
- Repo context is known for almost every row, yet removing the REPO group barely changes the AUC (see the ablation): what the repo statistics say is largely captured already by the author's own record in the repo and by the text.
- Insider/outsider comes from GitHub's `authorAssociation` as returned at collection time, not as it was when the PR was opened; a contributor who later became a member is counted as an insider, which slightly shifts the outsider population.

## Syllabus topics covered (and where in `pipeline/s9_merge.py`)

- **Logistic regression, binary cross-entropy (log loss), regularization ridge / lasso**: `lr()` with `l1_ratio=0` (L2) or `1` (L1); `candidates()`.
- **Support vector machines, hinge loss**: `LinearSVC` + `CalibratedClassifierCV` (Platt scaling).
- **Perceptron**: `Perceptron` (AUC from `decision_function`).
- **Naive Bayes**: `GaussianNB` (dense SVD features), `ComplementNB` (TF-IDF words).
- **k-nearest neighbours**: `KNeighborsClassifier` on SVD features.
- **Decision trees (information gain, ID3 idea)**: `DecisionTreeClassifier(criterion='entropy')`.
- **Ensembles: bagging, random forests, boosting**: `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `HistGradientBoostingClassifier`.
- **Multilayer perceptron, backpropagation, Adam**: `MLPClassifier` (solver adam by default).
- **Feature selection**: `SelectKBest(chi2)` in `chi2_pre()`; L1 penalty as embedded selection.
- **Dimensionality reduction**: TF-IDF -> `TruncatedSVD` (k = 50 / 100 / 300) in `dense_pre()`.
- **Handling imbalanced data (oversampling, undersampling)**: `resample()`, `set_balanced()`.
- **Missing data, scaling, encoding, feature engineering**: `prism/features.py` (median imputation + missing indicator, StandardScaler, OneHotEncoder, log1p).
- **Train/test splitting (by time)**: `prism/splits.py`; choices on val, one final test.
- **Evaluation: confusion matrix, ROC, AUC**: `metrics()`, `make_figures()`; bootstrap CIs in `bootstrap_auc()`.
- **Overfitting detection**: val vs test AUC, regularisation strength C chosen on val.

## Figures

- `reports/figures/s9_merge_roc_test.png`
- `reports/figures/s9_merge_confusion_test.png`
- `reports/figures/s9_merge_calibration_test.png`
- `reports/figures/s9_merge_coefficients.png`
- `reports/figures/s9_merge_merge_rate_by_quarter.png`
