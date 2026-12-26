# Step 6: repository types (clustering)

**Goal.** Group repositories by how they treat pull requests, so the recommendation reason can say e.g. "repo type: welcoming & fast", and so the merge model can optionally use the group as a feature.

**Data.** Each repo is described by its PR statistics as of 2025-07-01 (the end of the training period, so nothing from validation or test is used), over the previous 365 days: outsider merge rate, merge rate, median hours to first response, median days to merge, no-response rate (14 d), stale open rate (30 d), outsider share of PRs, PRs in last year. The time / volume columns get log1p (heavy tails), missing values the median, then standard scaling.

Repos listed: 300; with a downloaded PR history: 300; used for fitting (>= 10 PRs in the year): **216**; skipped for too little history: 84; skipped because the stored listing (newest 2000 PRs) does not reach back a full year before 2025-07-01: 0. After fitting, 216 repos get a type from the 2025-07-01 snapshot, 67 more (young repos, or listings cut off before 2025-07-01) from a 2026-07-31 snapshot (only if that year is fully covered), 17 stay unlabelled. Response-time stats come from the detailed linked PRs of step 2, the same source the training pairs, the merge model and the backend use.

## What was compared

All methods run on the same standardised features. Silhouette: how much closer a repo is to its own cluster than to the next one (-1..1, higher better). Davies-Bouldin: average similarity of each cluster to its closest neighbour (lower better). K-medoids with Manhattan distance is scored with a Manhattan silhouette (Davies-Bouldin is always Euclidean; sklearn offers no other distance for it).

### K-means, k = 2..8 (elbow + silhouette)

| k | inertia | silhouette | Davies-Bouldin | cluster sizes |
|---|---|---|---|---|
| 2 | 1420.8 | 0.244 | 1.859 | [164, 52] |
| 3 | 1221.2 | 0.181 | 1.740 | [133, 57, 26] |
| 4 | 1067.6 | 0.186 | 1.530 | [103, 65, 43, 5] |
| 5 | 981.2 | 0.138 | 1.568 | [73, 60, 45, 33, 5] |
| 6 | 911.0 | 0.139 | 1.662 | [63, 52, 38, 30, 28, 5] |
| 7 | 855.9 | 0.138 | 1.664 | [49, 44, 38, 33, 25, 22, 5] |
| 8 | 799.5 | 0.160 | 1.501 | [57, 42, 28, 28, 28, 18, 10, 5] |

### Best k per method, and each method at the chosen k

| method | distance | best k (silhouette) | best silhouette | sizes at best k | silhouette at k=2 | sizes at k=2 |
|---|---|---|---|---|---|---|
| K-means | euclidean | 2 | 0.244 | [164, 52] | 0.244 | [164, 52] |
| K-medoids | euclidean | 4 | 0.140 | [76, 68, 46, 26] | 0.131 | [117, 99] |
| K-medoids | manhattan | 3 | 0.146 | [93, 88, 35] | 0.144 | [115, 101] |
| CLARA | euclidean | 2 | 0.243 | [167, 49] | 0.243 | [167, 49] |
| CLARA | manhattan | 2 | 0.140 | [116, 100] | 0.140 | [116, 100] |
| agglomerative (ward) | euclidean | 3 | 0.142 | [108, 103, 5] | 0.132 | [113, 103] |
| agglomerative (complete) | euclidean | 2 | 0.528 | [211, 5] | 0.528 | [211, 5] |
| agglomerative (average) | euclidean | 2 | 0.501 | [210, 6] | 0.501 | [210, 6] |
| agglomerative (single) | euclidean | 2 | 0.638 | [215, 1] | 0.638 | [215, 1] |

A high silhouette with sizes like [21, 1] only means one outlier repo was split off; that is not a useful "repo type", which is why the selection rule rejects solutions with tiny clusters.

Agreement with the deployed grouping (adjusted Rand index, 1 = identical, 0 = chance): kmeans 1.00, agglomerative_ward 0.17, kmedoids_euclidean 0.11, kmedoids_manhattan 0.17, clara_euclidean 0.17, clara_manhattan 0.13.

### DBSCAN (min_samples = 5, eps from the knee of the k-distance plot = 2.32)

| eps | clusters | noise share | silhouette (non-noise) | sizes |
|---|---|---|---|---|
| 1.74 (0.75x knee) | 1 | 26% | - | [159] |
| 2.32 (1.0x knee) | 1 | 7% | - | [201] |
| 2.91 (1.25x knee) | 1 | 2% | - | [211] |

DBSCAN looks for dense regions and calls everything else noise. At the knee eps it found 1 cluster(s) with 7% noise. It is not deployed: repo behaviour is more of a continuum than separated dense blobs, the result swings a lot with eps, noise repos would get no type, and it has no rule for assigning a new repo.

## Chosen model: K-means, k = 2

Why: No k in 3-4 was within 0.05 of the best acceptable silhouette, so the best one was taken: kmeans k=2 (silhouette 0.244). Only K-means and K-medoids were candidates for deployment, because both assign a new repo with the simple nearest-centre rule (`prism/clustering.py: assign_repo_cluster`). The selection rule (no cluster smaller than 5% of repos or 2 repos; prefer k = 3-4 within 0.05 silhouette of the best) was fixed before looking at the results. Silhouette 0.244, Davies-Bouldin 1.859.

Cluster names come from a fixed rule (`name_clusters`): each name has a score from the cluster's average z-scores (e.g. "rarely merges outside PRs" = minus the outsider-merge-rate z-score) and a sanity check in raw units (e.g. that name needs an outsider merge rate below 50%). The best allowed (cluster, name) pairs are taken greedily, each name once, so re-running gives the same names.

| cluster | name | repos | outsider merge rate | merge rate | median hours to first response | median days to merge | no-response rate (14 d) | stale open rate (30 d) | outsider share of PRs | PRs in last year |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | middle of the road | 164 | 83% | 89% | 4.3 | 0.3 | 22% | 2% | 57% | 410.5 |
| 1 | slow to respond | 52 | 69% | 76% | 24.6 | 2.0 | 30% | 10% | 68% | 111.5 |

(Values are the median over the repos in each cluster, in raw units. Cluster sizes, largest first: [164, 52].)

## Does the repo type relate to merging? (descriptive check only)

Every (issue, PR) pair is assigned to a type using the repo stats known when that PR was opened. Pairs whose repo had fewer than 10 PRs in the previous year get "not enough history". Nothing was chosen from these numbers.

| split | cluster | n pairs | merge rate | n outsider pairs | outsider merge rate |
|---|---|---|---|---|---|
| train | not enough history | 31 | 94% | 15 | 87% |
| train | middle of the road | 5407 | 69% | 3172 | 60% |
| train | slow to respond | 1330 | 64% | 962 | 57% |
| train | *all* | 6768 | 68% | | |
| val | not enough history | 3 | 100% | 1 | 100% |
| val | middle of the road | 1405 | 64% | 868 | 53% |
| val | slow to respond | 361 | 57% | 250 | 44% |
| val | *all* | 1769 | 62% | | |
| test | not enough history | 23 | 57% | 19 | 47% |
| test | middle of the road | 2445 | 54% | 1638 | 43% |
| test | slow to respond | 863 | 54% | 672 | 44% |
| test | *all* | 3331 | 54% | | |

## Ablations (K-means, same k, preprocessing changed)

| variant | silhouette (own space) | ARI vs deployed |
|---|---|---|
| no_scaling | 0.307 | 0.20 |
| no_log1p | 0.437 | 0.46 |
| drop_n_prs_year | 0.346 | 0.49 |

ARI vs deployed shows how much the grouping changes (1 = same groups). Without scaling, columns with a larger numeric range (log PR count, log hours: 0 to about 8) carry more weight in the distance than the rates (0 to 1). Silhouettes computed in a different feature space are not directly comparable, so a higher silhouette for a variant does not make it the better choice.

## Honest caveats

- The silhouette of the chosen model is 0.24, which is weak structure: repo behaviour is a continuum, and the clusters are a convenient summary, not natural groups.
- The snapshot is taken at the end of the training period. For the merge model, the cluster of a training row should be computed from that row's own as-of-t repo stats with assign_repo_cluster (as done in the descriptive check), not taken from data/repo_clusters.csv, which would use statistics from after early training rows.
- Names are a rule-of-thumb summary of the centre (relative to the other repos in the data), not a judgement about any project.
- Silhouette is computed on the same points that were clustered; there is no labelled ground truth.

## Syllabus topics covered

- **Clustering / similarity and distance measures**: Euclidean and Manhattan distance (`prism/clustering.py: pairwise_distances`).
- **K-means**: `sklearn.cluster.KMeans`, elbow on inertia + silhouette (`pipeline/s6_repo_clusters.py: main`).
- **Choosing the model**: silhouette (`sklearn.metrics.silhouette_score`), Davies-Bouldin, cluster sizes; agreement between methods with the adjusted Rand index (`adjusted_rand_score`).
- **K-medoids**: PAM-style alternating assign/update in plain numpy (`prism/clustering.py: kmedoids`).
- **CLARA**: K-medoids on random subsamples, best medoids judged on all points (`prism/clustering.py: clara`).
- **Hierarchical agglomerative clustering with linkage methods**: `sklearn.cluster.AgglomerativeClustering` (ward / complete / average / single) and `scipy.cluster.hierarchy.linkage` + `dendrogram`.
- **DBSCAN**: `sklearn.cluster.DBSCAN`, eps from the k-distance plot (`knee_point`).
- **Data preprocessing**: missing data (`SimpleImputer(strategy='median')`), outliers / heavy tails (log1p), scaling (`StandardScaler`), dimensionality reduction for the plot (`TruncatedSVD`).

Figures: `reports/figures/s6_elbow_silhouette.png`, `s6_kdistance.png`, `s6_scatter.png`, `s6_dendrogram.png`.

