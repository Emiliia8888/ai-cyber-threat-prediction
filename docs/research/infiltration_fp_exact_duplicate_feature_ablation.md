# Exact Duplicate Feature Ablation in Infiltration False-Positive Clustering

## 1. Research objective

This study investigates whether exact duplicate numeric features affect
the geometry and partition structure of KMeans clusters formed from
confident false-positive (FP) network flows in the CIC-IDS2018
Infiltration cross-scenario setting.

The transfer direction is:

`Infil2 -> Infil1`

The primary objective is to determine whether removing redundant
coordinates changes the clustering of common false-positive observations.
A secondary objective is to identify which duplicate feature group, if
any, accounts for observed partition differences.

This is an unsupervised geometric sensitivity analysis. It does not
establish that duplicate features cause classification errors, nor does
it establish that a particular feature is a causal mechanism of
false-positive predictions.

## 2. Experimental design

### 2.1 Sampling and common observations

Five sampling seeds were evaluated:

`42, 123, 2024, 7, 99`.

Two overlap policies were considered:

- `overlap_kept`
- `overlap_removed`

For each seed and overlap policy, the analysis selected the intersection
of target row IDs available in the baseline and the `without_flow_iat_min`
assignments. All feature variants were clustered on exactly the same
common FP rows within a given seed-policy configuration.

The resulting common-row counts were:

| Sampling seed | Overlap kept | Overlap removed |
|---:|---:|---:|
| 42 | 429 | 427 |
| 123 | 454 | 452 |
| 2024 | 405 | 405 |
| 7 | 465 | 464 |
| 99 | 422 | 422 |

There are ten seed-policy configurations but only eight unique common-row
sets. For seeds 2024 and 99, the two overlap policies produce identical
common-row sets.

Pairwise row-set overlap was also examined:

- Cross-seed comparisons: 25.
- Mean cross-seed Jaccard similarity: 0.0396.
- Median cross-seed Jaccard similarity: 0.0417.
- Cross-seed Jaccard range: 0.0246-0.0519.
- Mean overlap relative to the smaller set: 7.88%.
- Same-seed comparisons between overlap policies: 3.
- Mean same-seed Jaccard similarity: 0.9963.
- Median same-seed Jaccard similarity: 0.9956.

The cross-seed samples have relatively low row overlap, but they are
derived from the same underlying traffic population. They must not be
treated as statistically independent datasets. The two policies for
seeds 2024 and 99 are duplicate confirmations on identical row sets,
not independent replications.

### 2.2 Source-trained preprocessing

The original source-training preprocessing was reproduced separately
for each sampling seed.

The source data were split using:

- Training fraction: 80%.
- Test fraction: 20%.
- `random_state=42`.
- Stratification by source labels.

A median imputer and `RobustScaler` were fitted on the source training
partition only. The fitted scaler was then applied to the target common
FP observations.

The transformed values were clipped to:

`[-10, 10]`

The same source-trained transformation and the same target observations
were used for all feature variants within each configuration.

This design avoids fitting the scaler on the target FP observations and
keeps the feature-space preprocessing consistent across the ablations.

### 2.3 KMeans configuration

The primary experiment evaluated:

- Number of clusters: `k = 2, 3, 4, 5`.
- KMeans `random_state=42`.
- `n_init=20`.
- Euclidean KMeans clustering.

The primary comparison therefore contains:

`5 sampling seeds x 2 overlap policies x 4 k values = 40 configurations`.

The main robustness experiment repeated the comparisons with
`n_init=100`.

Adjusted Rand Index (ARI) was used to compare partitions. ARI is
invariant to arbitrary permutations of cluster labels, so Hungarian
label alignment is not required for the ARI calculation. Label
alignment was used separately when examining individual observations
and cluster membership transitions.

## 3. Exact duplicate feature groups

An audit of the full Infil1 and Infil2 TCP datasets identified eight
groups of exact duplicate numeric features. The same equalities were
verified after source-trained scaling and clipping in the evaluated
common FP samples.

The groups were:

| Group | Exact duplicate features |
|---:|---|
| 1 | `Total Fwd Packets` = `Subflow Fwd Packets` |
| 2 | `Total Backward Packets` = `Subflow Bwd Packets` |
| 3 | `Fwd Packets Length Total` = `Subflow Fwd Bytes` |
| 4 | `Fwd Packet Length Mean` = `Avg Fwd Segment Size` |
| 5 | `Bwd Packet Length Mean` = `Avg Bwd Segment Size` |
| 6 | `Fwd PSH Flags` = `SYN Flag Count` |
| 7 | Eight all-zero features listed below |
| 8 | `Fwd URG Flags` = `CWE Flag Count` |

Group 7 contains:

- `Bwd PSH Flags`
- `Bwd URG Flags`
- `Fwd Avg Bytes/Bulk`
- `Fwd Avg Packets/Bulk`
- `Fwd Avg Bulk Rate`
- `Bwd Avg Bytes/Bulk`
- `Bwd Avg Packets/Bulk`
- `Bwd Avg Bulk Rate`

Across the eight groups, 22 of the 76 numeric features belong to
duplicate groups.

For the fully deduplicated representation, the first feature in each
group was retained and the other members were removed. This removes
14 columns, reducing the feature count from 76 to 62.

A separate variant additionally removed features that were constant
on the current common FP sample. This constant-feature removal is
sample-specific and should not be confused with the full-dataset
duplicate audit.

## 4. Feature variants and evaluation

The original ablation experiment compared:

1. `full_76`: all 76 numeric features.
2. `deduplicated`: 62 features after removing 14 redundant columns.
3. `deduplicated_constants_removed`: the deduplicated set with additional
   sample-constant features removed.

Further targeted experiments examined:

- Individual removal of each of the eight duplicate groups.
- Removal of `Avg Bwd Segment Size` alone.
- Removal of `Bwd Packet Length Mean` alone.
- Removal of both members of that duplicate pair.
- Comparison of group-5-only removal with full deduplication.

The primary partition comparison metric was ARI. The analysis also
recorded changed observation counts and row IDs.

Silhouette and inertia were retained as descriptive diagnostics.
However, raw inertia values across different feature dimensions are
not directly comparable. A change in silhouette across feature spaces
also requires caution because the underlying geometry and dimensionality
change.

## 5. Main duplicate-ablation results

### 5.1 Full feature set versus deduplicated feature set

Across the 40 seed-policy-k configurations, the initial
`n_init=20` comparison found:

- 39 of 40 comparisons had ARI exactly equal to 1.0.
- The remaining comparison had ARI 0.995279.
- The only difference occurred for sampling seed 99, `k=5`.
- Exactly one observation changed cluster membership in that
  configuration.

The changed observation was:

`target_row_id = 134208`

The same result appeared under both overlap policies for seed 99.
Those two policy results use the same common-row set and therefore
represent one underlying sample, not two independent observations
of the effect.

### 5.2 Individual duplicate-group ablation

Each duplicate group was removed individually and compared with
the full 76-feature baseline across all 40 configurations.

| Duplicate group | Identical partitions |
|---:|---:|
| 1 | 40/40 |
| 2 | 40/40 |
| 3 | 40/40 |
| 4 | 40/40 |
| 5 | 38/40 |
| 6 | 40/40 |
| 7 | 40/40 |
| 8 | 40/40 |

Only group 5 affected a partition:

`Bwd Packet Length Mean` = `Avg Bwd Segment Size`

The differences occurred only for seed 99, `k=5`, under the two
overlap-policy labels. Both labels refer to the same common-row set.

All other individual duplicate-group removals left the evaluated
partitions unchanged.

### 5.3 Which member of group 5 matters?

For seed 99, `overlap_kept`, `k=5`, individual ablations showed that
removing `Avg Bwd Segment Size` alone was sufficient to produce the
observed partition change.

Removing `Bwd Packet Length Mean` alone produced the same partition.
Removing both members also produced that same partition.

The same relationship was confirmed across all 40 configurations:

- Removing `Avg Bwd Segment Size` alone: mean ARI 0.999764,
  minimum ARI 0.995279.
- Removing `Bwd Packet Length Mean` alone: mean ARI 0.999764,
  minimum ARI 0.995279.
- Removing both: mean ARI 0.999764, minimum ARI 0.995279.

Each of these variants differed from the full baseline in only the
same two policy-labelled seed-99 `k=5` records.

### 5.4 Group-5 removal versus full deduplication

A direct comparison of three variants was performed:

- Full 76-feature representation.
- Group-5-only removal, retaining `Bwd Packet Length Mean`.
- Full 62-feature deduplication.

Across all 40 configurations, group-5-only removal and full
deduplication produced identical aligned assignments in 40/40 cases.

Their pairwise ARI was 1.0 in every configuration.

Thus, under the evaluated data and clustering settings, removing the
other 13 redundant columns did not add any partition changes beyond
those caused by removing one member of group 5.

## 6. Robustness to KMeans initialization

### 6.1 Initialization comparison across all configurations

The full-versus-deduplicated comparison was repeated using five
KMeans random states:

`0, 1, 42, 123, 2024`

with `n_init=20`.

This produced 200 comparisons across the 40 seed-policy-k
configurations.

| KMeans random state | Comparisons | Mean ARI | Minimum ARI | Identical partitions |
|---:|---:|---:|---:|---:|
| 0 | 40 | 1.000000 | 1.000000 | 40/40 |
| 1 | 40 | 1.000000 | 1.000000 | 40/40 |
| 42 | 40 | 0.999764 | 0.995279 | 38/40 |
| 123 | 40 | 0.999764 | 0.995279 | 38/40 |
| 2024 | 40 | 0.999764 | 0.995279 | 38/40 |

The only non-identical configuration remained seed 99, `k=5`.
The same observation, row 134208, accounted for the difference.

### 6.2 Focused seed-99, k=5 experiment with n_init=100

To examine whether the result was merely an initialization artefact,
a focused experiment used 20 KMeans random states (`0` through `19`)
and `n_init=100` for each of three variants:

- `full_76`
- `group5_removed_75`
- `deduplicated_62`

Each variant was internally stable:

- Full 76: 190/190 within-variant pairwise comparisons had ARI 1.0.
- Group-5-removed 75: 190/190 had ARI 1.0.
- Deduplicated 62: 190/190 had ARI 1.0.

The full feature set consistently produced one partition, while
group-5 removal and full deduplication consistently produced another.

| Variant | Cluster sizes | Inertia |
|---|---|---:|
| Full 76 | 24, 68, 92, 110, 128 | 14818.990728 |
| Group 5 removed, 75 | 23, 68, 92, 110, 129 | 14469.332737 |
| Deduplicated 62 | 23, 68, 92, 110, 129 | 14380.536917 |

The group-5-removed and fully deduplicated partitions were identical
in all 20 matching random-state comparisons.

The cross-variant ARI between full 76 and either reduced representation
was 0.995279. The difference was consistently attributable to one
observation.

The inertia values above are reported descriptively only. They should
not be used to claim that a lower-dimensional representation is
intrinsically better, because the feature spaces have different
dimensionalities.

### 6.3 All 40 configurations with n_init=100

The three-variant experiment was extended to all 40 configurations
using `n_init=100`.

| Comparison | Mean ARI | Minimum ARI | Identical partitions |
|---|---:|---:|---:|
| Full vs group-5 removal | 0.999764 | 0.995279 | 38/40 |
| Full vs full deduplication | 0.999764 | 0.995279 | 38/40 |
| Group-5 removal vs full deduplication | 1.000000 | 1.000000 | 40/40 |

The only differences again occurred for seed 99, `k=5`, under
the two overlap-policy labels. Both labels use the same underlying
common-row set.

Increasing `n_init` therefore did not eliminate the difference.
Instead, the focused 20-initialization experiment showed that each
feature representation converged consistently to its own partition
under the tested settings.

## 7. Detailed analysis of observation 134208

### 7.1 Membership change

For seed 99, `overlap_kept`, `k=5`, the full representation and
deduplicated representation differed for exactly one row:

`target_row_id = 134208`

After label alignment:

- Full representation: cluster 0.
- Deduplicated representation: cluster 4.

The cluster membership counts were:

| Aligned cluster | Full representation | Deduplicated representation |
|---:|---:|---:|
| 0 | 24 | 23 |
| 1 | 68 | 68 |
| 2 | 110 | 110 |
| 3 | 92 | 92 |
| 4 | 128 | 129 |

Clusters 1, 2 and 3 had identical memberships. Cluster 0 lost
only row 134208, and cluster 4 gained only that row.

The corresponding changes in the two affected centroids are
therefore explained by this single membership change.

### 7.2 Distance diagnostics

In the original `n_init=20` diagnostic, cluster IDs are reported
both in their original representation-specific form and after
Hungarian alignment to the full 76-feature reference:

| Representation | Assigned cluster (original label) | Assigned cluster (aligned label) | Assigned-center distance | Alternative-center distance | Distance margin |
|---|---:|---:|---:|---:|---:|
| Full 76 | 0 | 0 | 10.382476 | 10.663692 | 0.281216 |
| Deduplicated 62 | 1 | 4 | 10.468646 | 10.828183 | 0.359537 |

The distance calculations use each representation's original cluster
labels. The aligned label is shown only to make cluster correspondence
explicit; it does not change the underlying assignments or distances.

The observation is relatively close to a competing cluster in both
solutions. The membership change should therefore be interpreted
as a boundary-level partition difference, not evidence of a broad
reorganization of the clusters.

### 7.3 Fixed-centroid geometric diagnostic

A separate fixed-centroid diagnostic excluded row 134208 and used

the remaining 421 unchanged observations as the reference population.

It compared the observation's squared distances to reference

centroids labelled 0 and 4 in the full and deduplicated feature spaces.

The original calculation script and the procedure used to establish

these reference labels are not preserved among the experiment artifacts.

Accordingly, this diagnostic is treated as a supplementary geometric

analysis rather than an independently reproducible clustering result.

The squared-distance margin was defined as:

`distance_squared_to_cluster_0 - distance_squared_to_cluster_4`

A positive value means the observation is closer to reference cluster 4.

The original exploratory calculation reported the following margins:

- Full 76-feature space: +3.658793.
- Deduplicated 62-feature space: +5.937919.
- Arithmetic difference (deduplicated minus full): +2.279126.

The original calculation also identified `Avg Bwd Segment Size`,

which duplicates the retained `Bwd Packet Length Mean`, as the

largest removed-coordinate contribution. This feature-level result

cannot be independently verified from the preserved artifacts.

The reported margins are positive in both representations, indicating

that the observation was closer to reference cluster 4 under the

reported distance convention. However, because the calculation

procedure and reference-label construction are not reproducible from

the available artifacts, this result should be interpreted as

exploratory rather than as conclusive evidence of the geometric effect

of removing the duplicate feature.

It does not replace the independently documented refitted KMeans

comparison, which shows that the full and deduplicated models differ

for only one boundary observation in the affected configurations.

## 8. Interpretation

The results indicate that exact duplicate columns can implicitly
reweight dimensions in Euclidean clustering.

When two identical columns are retained, their shared information
contributes twice to squared Euclidean distances. Removing one
member of a duplicate pair removes that repeated coordinate and
can change the relative geometry of observations and cluster
centroids.

In this study, the effect was highly localized:

- Most tested partitions were unchanged.
- Only one duplicate group affected any evaluated partition.
- The effect was restricted to one observation in one underlying
  common-row sample at `k=5`.
- Removing group 5 alone reproduced the full-deduplication result.
- Increasing `n_init` to 100 did not remove the difference.

The evidence therefore supports a narrow conclusion: the repeated
`Bwd Packet Length Mean` / `Avg Bwd Segment Size` coordinate
influences one boundary-level assignment in the evaluated
seed-99, `k=5` configuration. The other duplicate groups did not
produce additional partition changes under the tested conditions.

This does not imply that duplicate features are harmless in all
clustering tasks, datasets, distance metrics or parameter settings.

## 9. Limitations

### 9.1 One underlying traffic population

All sampling configurations originate from the same CIC-IDS2018
Infiltration traffic data. Different sampling seeds do not create
independent datasets.

### 9.2 Overlap-policy dependence

The two overlap policies produce nearly identical row sets within
each seed. For seeds 2024 and 99, the common-row sets are identical.
Consequently, the ten seed-policy combinations correspond to only
eight unique common-row sets.

### 9.3 Limited scope of evaluated configurations

The conclusions apply to the tested source-to-target direction,
preprocessing, clipping, KMeans settings and common FP observations.
They should not be generalized automatically to other attack
scenarios, datasets, feature subsets, clustering algorithms or
distance metrics.

### 9.4 Feature-space dimensionality

Inertia depends on the number and scale of dimensions. Its raw values
cannot be compared directly across representations with different
feature counts. Silhouette values also describe different geometries
when the feature space changes.

### 9.5 Clustering is not causal explanation

The analysis describes sensitivity of an unsupervised partition
to duplicate coordinates. It does not establish why the original
classifier produced false positives, nor does it show that removing
a feature would improve predictive performance.

### 9.6 No production-model change

This is a diagnostic research experiment. The findings do not
justify changing the production prediction pipeline without
separate supervised evaluation, validation and regression testing.

### 9.7 Reproducibility of the supplementary geometric diagnostic

The fixed-centroid geometric diagnostic in Section 7.3 is not
independently reproducible from the preserved experiment artifacts
because its original calculation script and reference-label
construction procedure are unavailable. Its reported values are
retained as exploratory results and are not used as primary evidence
for the study's conclusions.

## 10. Conclusion

The audit identified eight groups of exact duplicate features,
comprising 22 of the 76 numeric columns. Removing redundant members
reduced the representation to 62 features.

Across the 40 seed-policy-k configurations, full deduplication
preserved the original KMeans partition in 38 configurations.
The two policy-labelled exceptions corresponded to the same
seed-99 common-row set and the same single changed observation,
row 134208, at `k=5`.

Individual group ablations identified group 5
(`Bwd Packet Length Mean` and `Avg Bwd Segment Size`) as the
only duplicate group that changed a partition in the evaluated configurations.
Removing either member alone, or both members, produced the same
partition as one another in the affected configuration. That
partition differed from the full 76-feature baseline only for
row 134208.

The result was robust to stronger KMeans initialization:
with `n_init=100`, each representation was internally stable
across 20 random states, while the full and reduced representations
continued to differ only for row 134208. Across all 40 configurations
with `n_init=100`, group-5-only removal and full deduplication
produced identical partitions in every case.

The principal finding is therefore not that deduplication broadly
changes Infiltration FP clusters, but that one repeated coordinate
can affect a single boundary observation under a specific
five-cluster configuration. The other duplicate groups did not
produce additional partition changes in the tested experiments.

The results support treating exact duplicate columns as redundant
coordinates in this particular clustering analysis. They do not,
by themselves, establish a need to alter the production classifier.

## 11. Reproducibility artifacts

The experiment implementation is:

- `src/prediction/real_data/analyze_infiltration_exact_duplicate_ablation.py`

The principal outputs are located in:

`reports/behavior_relabeling_v2/fp_cluster_feature_redundancy/`

Important artifacts include:

- `duplicate_ablation_metrics.csv`
- `duplicate_ablation_summary.csv`
- `duplicate_ablation_pairwise_ari.csv`
- `duplicate_ablation_pairwise_ari_summary.csv`
- `duplicate_scaling_diagnostics.csv`
- `bwd_segment_duplicate_pair_stability_all_40_configs.csv`
- `bwd_segment_duplicate_pair_stability_summary.csv`
- `individual_duplicate_group_ablation_all_40_configs.csv`
- `individual_duplicate_group_common_row_diagnostics.csv`
- `group5_vs_full_dedup_all_40_configs.csv`
- `full_vs_dedup_kmeans_initialization_stability.csv`
- `seed99_k5_n_init_100_stability.csv`
- `seed99_k5_three_variants_n_init_100.csv`
- `three_variants_all_40_configs_n_init_100.csv`
- `common_row_sets_pairwise_overlap.csv`
- `row_134208_boundary_diagnostics_kmeans_seeds.csv`
- `seed99_k5_overlap_kept_full_vs_deduplicated_assignment_changes.csv`
- `seed99_k5_overlap_kept_cluster_center_comparison.csv`

No production prediction-engine code was changed as part of this
research report.
