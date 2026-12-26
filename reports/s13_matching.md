# Step 13: does the matching idea work?

Script: `pipeline/s13_matching.py`. Profiles: each fixer's PRs already **merged before** the fix was opened (step 12), built with the same `prism.profile.profile_from_prs` and `prism.fit` formula as the web app. Requirement predictions are out-of-sample: validation issues from a model trained on train only, test issues from the saved model (train + validation). 1 right answer among 50 candidates; random gives MRR 0.090, hit@5 0.10, hit@10 0.20, AUC 0.5. MRR = mean of 1/rank.

Fixers with a downloaded history: {'train': 600, 'test': 600, 'val': 300}. Share with no earlier merged PR at all (no profile possible -> cold start): {'val': 0.056666666666666664, 'test': 0.10833333333333334}.

## Test A: is the real fixer's profile closer to the issue than other developers' profiles?

Validation (used to compare similarity measures):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| coverage (PRISM default) | 283 | 0.408 | 0.276 | 0.534 | 0.657 | 0.792 |
| coverage, libs+langs only | 283 | 0.434 | 0.314 | 0.548 | 0.657 | 0.802 |
| cosine | 283 | 0.495 | 0.371 | 0.611 | 0.731 | 0.840 |
| jaccard top-5 | 283 | 0.276 | 0.127 | 0.364 | 0.534 | 0.737 |
| neg. euclidean | 283 | 0.178 | 0.074 | 0.230 | 0.403 | 0.673 |
| baseline: languages only | 283 | 0.286 | 0.141 | 0.424 | 0.587 | 0.765 |

Best measure on validation: **cosine**.

Test:

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| coverage (PRISM default) | 535 | 0.340 | 0.207 | 0.458 | 0.563 | 0.734 |
| coverage, libs+langs only | 535 | 0.347 | 0.217 | 0.464 | 0.561 | 0.745 |
| cosine | 535 | 0.411 | 0.284 | 0.531 | 0.649 | 0.792 |
| jaccard top-5 | 535 | 0.198 | 0.054 | 0.288 | 0.447 | 0.696 |
| neg. euclidean | 535 | 0.156 | 0.064 | 0.181 | 0.327 | 0.627 |
| baseline: languages only | 535 | 0.223 | 0.099 | 0.323 | 0.497 | 0.706 |
| coverage, triplet-learned weights | 535 | 0.356 | 0.224 | 0.471 | 0.583 | 0.751 |

Variants on test (same coverage formula):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| coverage, profile WITHOUT same-repo PRs | 472 | 0.133 | 0.053 | 0.172 | 0.275 | 0.523 |
| coverage, TRUE fix tags (upper bound) | 535 | 0.353 | 0.228 | 0.480 | 0.583 | 0.752 |
| coverage, fixers with >= 3 earlier PRs | 496 | 0.362 | 0.238 | 0.492 | 0.583 | 0.767 |

95% bootstrap interval of (coverage MRR - random MRR) on test: [0.21897500225495528, 0.28306619081421625].

## Triplet loss: learned tag weights

5-fold cross-validation on validation fixers, MRR: hand-set weights 0.412 vs learned 0.429 (Test A task). Whether the app uses them is decided below with the app's own task (ranking issues, validation). Mean learned weight by tag type: {'lib': 0.9955492736070037, 'lang': 0.9089017148132341, 'area': 0.18738225743669115}.

## Test B: would PRISM have ranked the issue the developer really solved near the top?

Candidates: the solved issue + 49 random other merged issues of the same period (by other people).

**Choosing the app's fit formula on validation** (fit only, this ranking task):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| coverage, hand-set weights | 283 | 0.301 | 0.145 | 0.470 | 0.647 | 0.800 |
| coverage, triplet-learned weights | 283 | 0.334 | 0.173 | 0.509 | 0.657 | 0.809 |
| cosine, hand-set weights | 283 | 0.485 | 0.357 | 0.636 | 0.770 | 0.857 |
| cosine, triplet-learned weights | 283 | 0.500 | 0.382 | 0.636 | 0.742 | 0.849 |

Chosen: **cosine, triplet-learned weights** (highest validation MRR); the web app uses it.

Test (chosen fit formula):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| random | 535 | 0.103 | 0.032 | 0.114 | 0.211 | 0.505 |
| baseline: good-first-issue label only | 535 | 0.097 | 0.024 | 0.110 | 0.217 | 0.507 |
| merge model only | 535 | 0.269 | 0.157 | 0.350 | 0.477 | 0.664 |
| fit only | 535 | 0.399 | 0.279 | 0.527 | 0.641 | 0.789 |
| PRISM: fit x P(merge) | 535 | 0.413 | 0.292 | 0.525 | 0.630 | 0.793 |

Same test, profile built WITHOUT the developer's earlier PRs in the same repository (only fixers who have earlier work elsewhere; 12% of test fixers had earlier merged PRs only in the fix repo):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| random | 472 | 0.104 | 0.034 | 0.119 | 0.206 | 0.509 |
| baseline: good-first-issue label only | 472 | 0.098 | 0.023 | 0.119 | 0.222 | 0.513 |
| merge model only | 472 | 0.256 | 0.146 | 0.354 | 0.441 | 0.650 |
| fit only | 472 | 0.226 | 0.117 | 0.299 | 0.453 | 0.681 |
| PRISM: fit x P(merge) | 472 | 0.276 | 0.165 | 0.354 | 0.496 | 0.715 |

All fit variants on test (reported only, nothing chosen here):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| coverage, hand-set weights | 535 | 0.284 | 0.140 | 0.422 | 0.583 | 0.756 |
| coverage, triplet-learned weights | 535 | 0.306 | 0.170 | 0.434 | 0.581 | 0.762 |
| cosine, hand-set weights | 535 | 0.367 | 0.236 | 0.505 | 0.628 | 0.784 |
| cosine, triplet-learned weights | 535 | 0.399 | 0.279 | 0.527 | 0.641 | 0.789 |

Harder pool: the 49 others come from repositories of the same language:

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| random | 535 | 0.103 | 0.032 | 0.114 | 0.211 | 0.505 |
| baseline: good-first-issue label only | 535 | 0.096 | 0.021 | 0.123 | 0.217 | 0.510 |
| merge model only | 535 | 0.265 | 0.151 | 0.357 | 0.471 | 0.665 |
| fit only | 535 | 0.339 | 0.213 | 0.458 | 0.583 | 0.751 |
| PRISM: fit x P(merge) | 535 | 0.370 | 0.252 | 0.469 | 0.587 | 0.757 |

95% bootstrap intervals for MRR differences: PRISM - label-only [0.2766879745299051, 0.35355584468038037], PRISM - random [0.2722938539981336, 0.3474845650558467], fit-only - merge-only [0.0931295038421715, 0.16953040279389717].

## Test C: cold start (the developer only types 3 skills)

Fixers with >= 3 earlier PRs: 496; their 3 most frequent library/language tags are used as the 'typed' skills. kNN expansion uses 520 training-period developer profiles.

Validation (decides whether the app uses the kNN expansion):

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| full profile (earlier PRs) / fit only | 274 | 0.494 | 0.361 | 0.650 | 0.766 | 0.859 |
| full profile (earlier PRs) / PRISM: fit x P(merge) | 274 | 0.552 | 0.442 | 0.668 | 0.770 | 0.863 |
| 3 typed skills / fit only | 274 | 0.275 | 0.135 | 0.394 | 0.573 | 0.768 |
| 3 typed skills / PRISM: fit x P(merge) | 274 | 0.372 | 0.237 | 0.500 | 0.620 | 0.798 |
| 3 typed skills + kNN expansion / fit only | 274 | 0.269 | 0.135 | 0.372 | 0.529 | 0.754 |
| 3 typed skills + kNN expansion / PRISM: fit x P(merge) | 274 | 0.375 | 0.259 | 0.493 | 0.624 | 0.792 |

kNN expansion is NOT used by the app (it must beat plain typed skills by more than 0.005 validation MRR, fit only).

Test:

| method | n | MRR | hit@1 | hit@5 | hit@10 | AUC |
|---|---|---|---|---|---|---|
| full profile (earlier PRs) / fit only | 496 | 0.421 | 0.294 | 0.538 | 0.669 | 0.800 |
| full profile (earlier PRs) / PRISM: fit x P(merge) | 496 | 0.461 | 0.353 | 0.560 | 0.663 | 0.808 |
| 3 typed skills / fit only | 496 | 0.263 | 0.139 | 0.371 | 0.526 | 0.742 |
| 3 typed skills / PRISM: fit x P(merge) | 496 | 0.330 | 0.204 | 0.456 | 0.597 | 0.768 |
| 3 typed skills + kNN expansion / fit only | 496 | 0.252 | 0.129 | 0.349 | 0.510 | 0.723 |
| 3 typed skills + kNN expansion / PRISM: fit x P(merge) | 496 | 0.328 | 0.202 | 0.458 | 0.583 | 0.761 |
