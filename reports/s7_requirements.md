# Step 7: hidden requirements (which languages, areas and libraries a fix needs)

Script: `pipeline/s7_requirements.py`; shared helpers: `prism/requirements.py`; model: `models/requirements.joblib`.

## What was done

For every merged fix we know the *tags* of the real pull request: languages of the touched files (`lang:*`), generic areas (`area:tests`, `area:docs`, `area:ci`, ...) and libraries imported by the touched code (`lib:*`). The task is **multi-label classification**: from the issue text and the repository's earlier fixes, give every tag a probability.

- **Rows.** Merged fixes whose repository code was downloaded (`code_read == 1`), because only there are library tags known (elsewhere a missing `lib:` tag means *unknown*, not *no*). Train 4620 / validation 1101 / test 1809 rows from 274 repos (out of 7530 merged rows in total). Split by the time the PR was opened: train before 2025-07-01, validation until 2026-01-01, test until 2026-07-31 (`prism/splits.py`).
- **Tags predicted (vocabulary).** Tags present in at least 10 training fixes from at least 3 different repos, minus `lang:text`: 197 tags (163 lib, 27 lang, 7 area). Rarer tags cannot be learned from so few examples, and a tag seen in only one or two repos is really the identity of a repo, not a skill.
- **Features.** (a) TF-IDF of issue title (twice) + body, unigrams and bigrams (`make_preprocessor`); (b) the **repo prior**: for each tag, the share of the same repo's fixes *merged before this PR was opened* that had the tag, plus `prior_n = log1p(number of those fixes)` (`add_prior_columns`, per-repo cumulative counts + `np.searchsorted`, so it never sees the future). When a repo has no earlier fixes, the prior falls back to the global training frequency.
- **Choice.** Every model and hyper-parameter was chosen on validation by **label ranking average precision (LRAP)**: for each issue, how high the real tags are ranked among all tags. That is what the web page uses (it shows the top tags). The chosen configuration was refit on train + validation and evaluated **once** on test.

## Metrics in one line each

- **micro AUC**: ROC-AUC over all (issue, tag) pairs pooled. Rewards knowing that common tags are common, so even the global-frequency baseline scores well on it.
- **macro AUC**: ROC-AUC per tag, averaged over tags that have both classes in the split. A constant guess gets 0.5 here, so this shows whether the model tells issues apart.
- **LRAP**: per issue, average precision of the tag ranking (1 = all real tags ranked first).
- **lib P@3**: among the 3 highest-scored library tags, the share that the fix really used (rows with at least one library tag only).
- **micro-F1**: F1 after turning scores into yes/no with one threshold chosen on validation.

## Validation results (models trained on train only)

Best configuration of each family (all configurations are in the JSON).

| model | micro AUC | macro AUC | LRAP | lib P@3 | micro-F1 | lib macro AUC | lang macro AUC | area macro AUC |
|---|---|---|---|---|---|---|---|---|
| baseline: global tag frequency | 0.880 | 0.500 | 0.493 | 0.172 | 0.397 | 0.500 | 0.500 | 0.500 |
| baseline: repo prior only | 0.945 | 0.892 | 0.712 | 0.476 | 0.620 | 0.899 | 0.880 | 0.775 |
| blend(C=30.0,weight=0.3)[text+prior] | 0.970 | 0.915 | 0.757 | 0.489 | 0.636 | 0.920 | 0.910 | 0.818 |
| linsvc(C=0.001,loss=squared_hinge)[text+prior] | 0.945 | 0.875 | 0.722 | 0.455 | 0.613 | 0.885 | 0.841 | 0.763 |
| logreg(C=0.01,class_weight=None)[text+prior] | 0.963 | 0.902 | 0.713 | 0.448 | 0.607 | 0.916 | 0.857 | 0.757 |
| mlp(hidden=(32,),alpha=0.001,epochs=200)[text+prior+svd150] | 0.957 | 0.897 | 0.708 | 0.443 | 0.595 | 0.909 | 0.862 | 0.760 |
| cnb(alpha=0.1)[text] | 0.907 | 0.704 | 0.648 | 0.367 | 0.525 | 0.692 | 0.756 | 0.791 |
| mnb(alpha=0.1)[text] | 0.912 | 0.704 | 0.643 | 0.341 | 0.534 | 0.692 | 0.756 | 0.791 |
| knn(k=40)[text+svd150] | 0.914 | 0.759 | 0.620 | 0.317 | 0.515 | 0.754 | 0.788 | 0.764 |

**Chosen:** `blend(C=30.0,weight=0.3)[text+prior]`. Highest validation LRAP (0.757) of all 33 configurations; the repo-prior baseline reaches 0.712 and the global-frequency baseline 0.493.

## Ablation: does the text add anything beyond the repo's history?

Variants with different inputs: the blend's own text-only logistic regression; a logistic regression on the prior columns only and one on text + prior together (both with the C tuned for the single logistic regression above); the blend; the blend with SVD-reduced text. Validation numbers are from models trained on train; test numbers from the same configurations refit on train + val (reported only, nothing was chosen with them).

| inputs | val LRAP | val macro AUC | val lib P@3 | test LRAP | test macro AUC | test lib P@3 |
|---|---|---|---|---|---|---|
| prior shares (baseline 2) | 0.712 | 0.892 | 0.476 | 0.702 | 0.870 | 0.490 |
| text only (LR) | 0.664 | 0.850 | 0.368 | 0.664 | 0.827 | 0.380 |
| prior only (LR) | 0.713 | 0.902 | 0.447 | 0.718 | 0.897 | 0.472 |
| text + prior, one LR | 0.713 | 0.902 | 0.448 | 0.718 | 0.898 | 0.471 |
| text + prior, blend | 0.757 | 0.915 | 0.489 | 0.757 | 0.906 | 0.512 |
| SVD150(text) + prior, blend | 0.753 | 0.919 | 0.489 | 0.756 | 0.905 | 0.516 |

On validation, text alone gives LRAP 0.664, the repo history alone 0.713 (raw prior shares: 0.712) and both together 0.757. Adding the text to the prior helps (difference to the best prior-only variant: +0.044 LRAP). Most of what a fix touches is predictable from what the same repo's earlier fixes touched; the text mainly helps to tell which of the repo's usual tags apply to this particular issue.

## Test results (chosen model refit on train + val; touched once)

| model | micro AUC | macro AUC | LRAP | lib P@3 | micro-F1 | lib macro AUC | lang macro AUC | area macro AUC |
|---|---|---|---|---|---|---|---|---|
| baseline: global tag frequency (train+val) | 0.888 | 0.500 | 0.525 | 0.207 | 0.433 | 0.500 | 0.500 | 0.500 |
| baseline: repo prior only | 0.932 | 0.870 | 0.702 | 0.490 | 0.617 | 0.872 | 0.891 | 0.753 |
| chosen: blend(C=30.0,weight=0.3)[text+prior] | 0.966 | 0.906 | 0.757 | 0.512 | 0.633 | 0.909 | 0.917 | 0.805 |

On test the chosen model reaches LRAP 0.757 against 0.702 for the repo-prior baseline and 0.525 for the global frequency. It beats both baselines.

## Likely folder (kNN over the same repo's earlier fixes)

For an issue, take the k most similar earlier fixes **in the same repo** (cosine similarity of TF-IDF vectors; only fixes merged before the PR was opened) and vote for their top-level folders, each vote weighted by similarity (`predict_dirs`, `rank_dirs`). Baseline: the folder the repo's earlier fixes touched most often. hit@1 = the top folder is one the fix touched; hit@3 = one of the top 3 is. All merged rows are used here (folders are known for every merged fix). k = 3 was chosen on validation by hit@1.

| split | rows | no earlier fix (skipped) | baseline hit@1 | kNN hit@1 | baseline hit@3 | kNN hit@3 |
|---|---|---|---|---|---|---|
| val | 1067 | 28 | 0.733 | 0.753 | 0.895 | 0.904 |
| test | 1715 | 84 | 0.710 | 0.743 | 0.906 | 0.915 |

On test the kNN gets hit@1 0.743 vs 0.710 for the most-common-folder baseline (hit@3 0.915 vs 0.906). Similar past issues point to the right folder more often than the repo's habit does.

## Honest caveats

- Small data on this run: 4620 training fixes from 274 repos, 1101 validation and 1809 test fixes. Many tags have only a handful of positives in validation, so per-tag AUCs are noisy (see `reports/figures/s7_per_label_auc.png`).
- Every merged fix in this run comes from a repo whose code was downloaded, so no row had to be dropped for unknown library tags.
- Library tags come from the imports of the touched files, not only from lines the fix added, so a tag like `lib:pytest` means 'the fix touched a file that uses pytest'. That is the skill a contributor needs to read the code, but it is a loose label.
- The prior uses only fixes in this dataset (PRs linked to an issue), not every PR of the repo, so for small repos it rests on few examples (prior_n tells the model how many).
- Rows with no earlier fix in the same repo: train 6.6%, val 2.5%, test 4.6%. For them the prior is the global frequency.
- micro AUC looks high for every method, including the constant global-frequency baseline, because it pools all tags and common tags are easy. Judge the models by macro AUC, LRAP and lib P@3.
- The threshold for micro-F1 was chosen on validation by a model trained on train only and reused for the model refit on train + val.
- The blend weight is not sharply determined: with C=30.0, validation LRAP only moves between 0.746 and 0.757 across weights [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6] (macro AUC between 0.914 and 0.916). A small weight is enough to matter: issues of the same repo at about the same time share almost the same prior, so the text term is what orders them differently.
- Gain of the blend over the prior alone, by tag group (validation macro AUC): lib +0.021, lang +0.030, area +0.043; validation lib P@3 0.489 vs 0.476 (test: 0.512 vs 0.490). Library tags gain least: which libraries a fix touches is mostly a property of the repo.

## Syllabus topics covered

- **Data preprocessing / feature engineering:** TF-IDF (`make_preprocessor` in `prism/features.py`), time-safe repo prior (`add_prior_columns` in `prism/requirements.py`), scaling (`StandardScaler`), missing data (prior falls back to the training frequency; `SimpleImputer`).
- **Dimensionality reduction:** `TruncatedSVD` (LSA) for kNN, the MLP and the SVD ablation.
- **Train/test splitting:** time-based train / validation / test (`prism/splits.py`); all choices on validation, one refit, one test run.
- **Logistic regression, binary cross-entropy, regularisation (ridge / L2, parameter C):** `OneVsRestClassifier(LogisticRegression)` in `build()`.
- **Support vector machines, hinge loss:** `OneVsRestClassifier(LinearSVC())`, plain hinge (best val LRAP 0.664) vs squared hinge (best val LRAP 0.722); ranked by `decision_function`.
- **Naive Bayes:** `MultinomialNB`, `ComplementNB` (one-vs-rest, text only).
- **k-nearest neighbours, similarity measures (cosine):** `CosineKNNTagger` and `rank_dirs` / `predict_dirs` in `prism/requirements.py`.
- **Multilayer perceptron, backpropagation, Adam:** `MLPClassifier` on SVD(text) + prior.
- **Ensembles (averaging two models):** `PriorBlend` in `prism/requirements.py`: weight x text-only logistic regression + (1 - weight) x repo prior, weight chosen on validation.
- **Handling imbalanced data:** `class_weight='balanced'` tried for logistic regression (most tags are rare): at the same C, val LRAP 0.518 vs 0.712 without it, val macro AUC 0.882 vs 0.893. Re-weighting each tag separately inflates the scores of rare tags: it changes the per-tag ranking (macro AUC) little but mixes up the ranking ACROSS tags (LRAP).
- **Evaluation with ROC and AUC:** micro / macro ROC-AUC per tag group (`group_metrics`), plus ranking precision and F1 at a validation-chosen threshold.
- **Overfitting and how to detect it:** compare train-only validation scores with the test scores; C / alpha tuned on validation.
