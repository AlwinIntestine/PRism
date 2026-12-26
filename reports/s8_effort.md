# Effort prediction (step 8)

Script: `pipeline/s8_effort.py`. Model: `models/effort.joblib`. Numbers: `reports/s8_effort.json`.

## What is predicted

For merged issue-PR pairs, the size of the real fix: **small** (<= 30 lines changed), **medium** (31-200) or **large** (> 200). Inputs: issue text (TF-IDF), issue features and repo features as of the moment the PR was opened. Author features are deliberately left out: effort should describe the issue, and in the app the 'author' is the user.

Rows (time split, merged pairs only):

| split | rows | small | medium | large |
|---|---|---|---|---|
| train | 4620 | 2094 | 1653 | 873 |
| val | 1101 | 473 | 370 | 258 |
| test | 1809 | 524 | 704 | 581 |

Share of large fixes: train 19%, val 23%, test 32%. When the class mix moves over time, test scores (and especially the majority baseline) can differ from validation.

Main metric: **macro-F1** (the average of the F1 of each class), so a model cannot look good by always saying 'small'. We also report accuracy, log loss (only for models that give probabilities) and confusion matrices.

## Validation results (models fit on train, scored on val)

| model | val macro-F1 | val accuracy | val log loss | best hyper-parameters |
|---|---|---|---|---|
| baseline: majority | 0.200 | 0.430 | 1.076 | - |
| baseline: repo_only | 0.422 | 0.460 | n/a | - |
| baseline: label_only | 0.200 | 0.430 | n/a | - |
| random_forest | 0.482 | 0.503 | 0.991 | `{'max_depth': None, 'min_samples_leaf': 5}` |
| hist_gradient_boosting | 0.481 | 0.498 | 0.988 | `{'max_depth': 3}` |
| logreg_multinomial | 0.477 | 0.487 | 1.002 | `{'C': 0.3}` |
| logreg_unweighted | 0.473 | 0.490 | 1.031 | `{'C': 3}` |
| multinomial_nb | 0.471 | 0.495 | 1.143 | `{'alpha': 0.1, 'fit_prior': True}` |
| complement_nb | 0.471 | 0.489 | 1.027 | `{'alpha': 0.3}` |
| bagging_trees | 0.459 | 0.479 | 0.996 | `{'tree_min_samples_leaf': 20}` |
| mlp | 0.448 | 0.466 | 1.120 | `{'alpha': 0.001, 'hidden_layer_sizes': (64,)}` |
| knn | 0.438 | 0.493 | 1.352 | `{'n_neighbors': 31}` |
| decision_tree_entropy | 0.437 | 0.446 | 2.062 | `{'max_depth': 6}` |
| adaboost | 0.435 | 0.459 | 1.052 | `{'tree_max_depth': 2, 'learning_rate': 0.5}` |
| linear_svm_hinge | 0.385 | 0.479 | n/a | `{'C': 0.03}` |
| regression->bucket: linear_least_squares | 0.423 | 0.481 | n/a | - |
| regression->bucket: ridge | 0.423 | 0.481 | n/a | alpha=0.01 |
| regression->bucket: lasso | 0.426 | 0.485 | n/a | alpha=0.0003 |
| regression->bucket: sgd_mse | 0.277 | 0.353 | n/a | - |
| regression->bucket: sgd_huber | 0.389 | 0.450 | n/a | - |
| regression->bucket: sgd_mae | 0.404 | 0.460 | n/a | - |

Baseline notes: always 'small'; log loss uses the train class frequencies as the probabilities. Repo-only: repo_median_pr_lines known for 97% of val rows; the rest fall back to the majority class. Label-only: majority class is 'small' already, so this rule predicts the same as the majority baseline.

Best baseline on val: repo_only (0.422). Chosen model random_forest: 0.482 (difference +0.060).

Figure: `reports/figures/s8_effort_model_comparison.png`.

## Chosen model and the honest comparison

* Deployed: **random_forest** with `{'max_depth': None, 'min_samples_leaf': 5}`, chosen because it has the highest val macro-F1 among classifiers that output class probabilities (the UI needs 'small fix (72%)').
* Regression then bucketing (best: **lasso**, 0.426) did not beat the chosen classifier (0.482).
* The hyper-parameters were picked on val, so the val score is a little optimistic; the test score is the honest one.

## Test results (chosen model refit on train+val, test used once)

| model | test macro-F1 | test accuracy | test log loss |
|---|---|---|---|
| **random_forest** | 0.475 | 0.477 | 1.014 |
| baseline: majority | 0.150 | 0.290 | 1.157 |
| baseline: repo_only | 0.440 | 0.448 | n/a |
| baseline: label_only | 0.150 | 0.290 | n/a |
| regression->bucket: lasso (not deployed) | 0.420 | 0.467 | n/a |

On test the model beats the best baseline (repo_only, 0.440); difference +0.035 macro-F1.

Test confusion matrix (rows = true, columns = predicted; small / medium / large):

| true \ pred | small | medium | large |
|---|---|---|---|
| small | 336 | 106 | 82 |
| medium | 315 | 213 | 176 |
| large | 147 | 121 | 313 |

Per-class test F1: small 0.508, medium 0.372, large 0.543. Figure: `reports/figures/s8_effort_confusion.png`.

## Ablations (same model and hyper-parameters, different inputs)

Model used: random_forest. Val = fit on train; test = fit on train+val. Not used for any choice.

| inputs | val macro-F1 | test macro-F1 |
|---|---|---|
| text_only | 0.435 | 0.445 |
| repo_only | 0.393 | 0.390 |
| issue_only | 0.431 | 0.417 |
| text_plus_issue_no_repo | 0.468 | 0.457 |
| all | 0.482 | 0.475 |

Read it as: how much each input group carries on its own, and whether adding repo context helps on top of text + issue features. The repo PR history window is empty (repo_history_missing = 1) for 0.2% of train, 0.1% of val, 0.4% of test rows, and repo_median_pr_lines is known for 97% of val / 95% of test rows; missing values are imputed (median + a missing-indicator column). (The 'all' row can differ from the validation table above in the third decimal: the Pipeline computes the same features with fit_transform, which stores the sparse matrix in a different order, and the lbfgs solver stops at a tolerance, so the result is not bit-identical.)

## Overfitting demonstration (decision tree, entropy)

Train vs val macro-F1 for max_depth 1..25 (`reports/figures/s8_effort_tree_depth_curve.png`). Depth 1: train 0.290 / val 0.295; best val at depth 6: train 0.503 / val 0.437; depth 25: train 1.000 / val 0.381. As the tree gets deeper the training score keeps rising towards 1 (it memorises the training rows) while the validation score stops improving and falls. The growing gap between the two curves is how we detect overfitting; the depth where val peaks is where to stop. (This curve uses no min_samples_leaf, so its best depth can differ from the tuned tree in the table above, which also requires 5 rows per leaf.)

## Regression view: predicting log1p(lines changed)

**Simple linear regression** (one input, y ~ log_body_len): slope -0.099, intercept 4.354, R^2 train 0.008, val -0.015. R^2 is the share of the variance of y explained by the line (1 = perfect, 0 = no better than predicting the mean, negative = worse than the mean).

| regressor (all features) | val R^2 | val MSE | val MAE | train R^2 | bucketed val macro-F1 |
|---|---|---|---|---|---|
| linear_least_squares | 0.226 | 2.791 | 1.312 | 0.249 | 0.423 |
| ridge (alpha=0.01) | 0.226 | 2.791 | 1.312 | 0.249 | 0.423 |
| lasso (alpha=0.0003) | 0.224 | 2.799 | 1.317 | 0.247 | 0.426 |
| sgd_mse | -106001825.904 | 382164219.172 | 12327.453 | -13341846274770.242 | 0.277 |
| sgd_huber | 0.155 | 3.047 | 1.386 | 0.169 | 0.389 |
| sgd_mae | 0.157 | 3.038 | 1.381 | 0.171 | 0.404 |

* **Least squares** (`LinearRegression`) minimises MSE; if the noise is Gaussian this is exactly the maximum-likelihood estimate, which is why MSE is the 'default' regression loss.
* Small alphas won on val: with 138 dense inputs and 4620 rows, plain least squares overfits only mildly (train R^2 0.249 vs val 0.226; part of that gap is the time shift between train and val), so strong regularisation only removes useful signal.
* **Ridge** (L2) shrinks all coefficients; **Lasso** (L1) set **9 of 138** coefficients exactly to zero at alpha=0.0003 - embedded feature selection. Zeros per alpha (stronger penalty = fewer features kept): alpha 0.0003: 9 zero (val R^2 0.224), alpha 0.001: 52 zero (val R^2 0.207), alpha 0.003: 95 zero (val R^2 0.171), alpha 0.01: 108 zero (val R^2 0.146), alpha 0.03: 115 zero (val R^2 0.143), alpha 0.1: 130 zero (val R^2 0.120).
* **SGDRegressor** compares loss functions with the same optimiser (stochastic gradient descent): `squared_error` = MSE, `huber` (epsilon=1.0 in log-lines units: squared for small errors, linear for big ones, so outliers pull less), `epsilon_insensitive` with epsilon=0 = absolute error (MAE), which aims at the median rather than the mean. All three SGD runs score below the exact least-squares solution on val R^2: SGD takes noisy steps with a shrinking learning rate and stops before reaching the optimum, and it also adds a small L2 penalty, so this compares the losses under one optimiser rather than finding the best line.
* **Checking model adequacy** (`reports/figures/s8_effort_residuals.png`, best regressor linear_least_squares): residual mean 0.097, std 1.668, correlation with fitted 0.037. A good linear model shows a structureless cloud around 0 with constant spread and a roughly bell-shaped histogram. A funnel shape would mean the error grows with the prediction (non-constant variance); a curve would mean a missing non-linear effect; a skewed or two-humped histogram would mean the Gaussian-noise assumption behind least squares does not hold. A clear slope (residuals above 0 at one end, below at the other) is regression to the mean: the model is too timid and predicts close to the average. The thin diagonal stripes in the lower-left of the scatter are not a modelling problem: rows whose fix changed exactly 0, 1, 2, ... lines have the same true y, so their residual (y - fitted) falls on a line of slope -1.
* Test (refit on train+val, lasso): R^2 0.140, MSE 2.886, MAE 1.347.

## Caveats

* Fix size is noisy: the same issue can be fixed in 10 lines or 300 depending on the contributor, tests, and refactoring, so a modest macro-F1 is expected. Text alone rarely says how big a change will be.
* Only merged PRs have an effort label, so the model learns 'size of fixes that got merged'.
* `self_issue` (the PR author also opened the issue) is left out on purpose: it depends on who fixes the issue, i.e. it is an author feature. In the app the author is the user, who has rarely opened the issue.
* Test rows are touched once for the chosen model. The test columns of the ablation table and the regression->bucket test row are extra read-outs for the report; none of them was used for any choice.
* class_weight='balanced' (and oversampling for the MLP) raise minority-class recall, but in principle make the probabilities behave as if the classes were equally common, which can hurt calibration. Here the val log loss of logistic regression is 1.002 balanced vs 1.031 unweighted - balanced is NOT worse on val, probably because val has more large fixes than train (the class mix drifts towards the rarer classes over time).
* The MLP's early stopping uses a random 10% of the training rows internally; this only decides when to stop training, all model selection is on the time-based val split.
* kNN has no class_weight; it is left unweighted.
* liblinear may warn that the hinge-loss SVM did not fully converge for the largest C in its grid; the SVM gives no probabilities and is not deployed, so this does not affect the shipped model.
* To keep run time under ~10 minutes, bagging_trees, hist_gradient_boosting, mlp were tuned on at most 6000 random train rows (used here: 4620), which may slightly handicap them. The deployed model is always refit on all train+val rows.
* Results are on the current data slice and will change when the full dataset is built.

## Syllabus topics covered (and where)

| topic | where in `pipeline/s8_effort.py` |
|---|---|
| Categorical cross-entropy (softmax) | `LogisticRegression` (multinomial by default with lbfgs). With integer class labels this is what deep-learning libraries call *sparse* categorical cross-entropy |
| Hinge loss, SVM | `LinearSVC(loss='hinge')` |
| MSE, MAE, Huber losses | `SGDRegressor(loss='squared_error' / 'epsilon_insensitive', epsilon=0 / 'huber')`, `mean_squared_error`, `mean_absolute_error` |
| Stochastic gradient descent, Adam | `SGDRegressor`; `MLPClassifier(solver='adam')` |
| Linear regression (simple, multiple), least squares, maximum likelihood, R^2 | `LinearRegression`, `r2_score` |
| Checking model adequacy | residual-vs-fitted plot and residual histogram |
| Regularisation (ridge, lasso), feature selection | `Ridge`, `Lasso` (zero coefficients) |
| Overfitting and how to detect it | decision-tree depth curve (train vs val) |
| Logistic regression | `LogisticRegression` |
| Naive Bayes | `MultinomialNB`, `ComplementNB` |
| k-nearest neighbours, distance measures | `KNeighborsClassifier` (Euclidean on scaled features) |
| Decision trees, information gain, ID3 | `DecisionTreeClassifier(criterion='entropy')` |
| Ensembles: bagging, random forest, boosting | `BaggingClassifier`, `RandomForestClassifier`, `AdaBoostClassifier`, `HistGradientBoostingClassifier` |
| Neural networks (MLP, backpropagation) | `MLPClassifier` |
| Confusion matrix | `confusion_matrix`, `s8_effort_confusion.png` |
| Preprocessing: missing data, scaling, encoding, feature engineering, dimensionality reduction | `make_preprocessor` (median imputation + indicator, `StandardScaler`, `OneHotEncoder`, TF-IDF, `TruncatedSVD`), `add_engineered` (log transforms of skewed counts) |
| Imbalanced data (oversampling) | `class_weight='balanced'`; `oversample()` (random oversampling with `resample`) for the MLP |
| Train/test splitting | time-based train / val / test from `prism/splits.py` |
