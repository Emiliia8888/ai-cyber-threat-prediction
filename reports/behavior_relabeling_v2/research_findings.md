
## TCP Flag Patterns and Conditional Association with Flow IAT Min

### Objective

This experiment investigated whether TCP flag patterns are associated with the binary regime of `Flow IAT Min` (`Flow IAT Min > 1000`) beyond the information explained by the exact numbers of forward and backward packets.

### Methodology

The analysis used the full Infil2 dataset and retained TCP traffic labelled as Infiltration.

Seven TCP flag-count features were combined into a categorical `flag_pattern`:

- ECE Flag Count
- RST Flag Count
- CWE Flag Count
- URG Flag Count
- SYN Flag Count
- PSH Flag Count
- ACK Flag Count

The binary target was defined as:

- `0`: Flow IAT Min ≤ 1000
- `1`: Flow IAT Min > 1000

To control for packet counts, observations were stratified by the exact pair of `Total Fwd Packets` and `Total Backward Packets`.

Only flag-pattern cells containing at least 20 observations were retained. Strata containing fewer than two eligible flag patterns were excluded.

A conditional likelihood-ratio statistic (G²) was calculated by summing the within-stratum association statistics. Statistical significance was assessed using 999 permutations. Within each exact packet-count stratum, the binary target labels were shuffled while preserving the stratum-specific target distribution.

### Results
| Metric | Result |
|---|---:|
| Retained observations | 25,651 |
| Exact packet-count strata | 33 |
| Permutations | 999 |
| Observed conditional G² | 5,623.7004 |
| Permutation null mean | 26.0934 |
| Permutation null 95th percentile | 39.6532 |
| Permutation p-value | 0.00100 |

The observed conditional G² statistic was substantially greater than the 95th percentile of the permutation null distribution.

The permutation p-value was 0.001, which is the minimum attainable value with 999 permutations using the plus-one correction.

### Interpretation

The results provide strong evidence of an association between TCP flag patterns and the binary `Flow IAT Min` regime that remains after controlling for the exact numbers of forward and backward packets.

Therefore, TCP flag patterns contain information about whether `Flow IAT Min` exceeds the selected threshold that cannot be explained by these two packet-count variables alone.

This finding supports the hypothesis that TCP flag patterns capture additional traffic-structure information associated with the observed `Flow IAT Min` regime.

However, the result does not establish causality and does not demonstrate that TCP flags explain information independently of all other traffic features.

### Limitations

- The experiment was conducted only on the Infil2 dataset.
- The analysis controlled for exact forward and backward packet counts, but not for all potentially relevant traffic characteristics.
- The minimum cell-size requirement of 20 and the exclusion of strata with fewer than two eligible patterns restrict the inference to the retained subset.
- The threshold of 1000 was exploratory rather than independently pre-registered.
- The result concerns a binary regime of `Flow IAT Min`, not its full continuous distribution.
- The 999-permutation test provides a minimum attainable p-value of 0.001.

### Research Implication

The result suggests that the relationship between `Flow IAT Min` and TCP flag patterns should be considered when investigating feature redundancy and shared behavioral information in Infiltration false-positive clustering.

A further analysis is required to determine whether `Flow IAT Min` contributes unique information after accounting for TCP flags, Idle features, and other correlated traffic characteristics.


## TCP Flag Incremental Predictive Information for Flow IAT Min

### Objective

This series of experiments investigated whether seven TCP flag-count features provide additional predictive information about the binary regime of `Flow IAT Min` beyond a set of broader traffic-control features.

The main research question was whether TCP flags improve the prediction of:

- `0`: Flow IAT Min ≤ threshold
- `1`: Flow IAT Min > threshold

The analysis also examined whether the observed contribution was consistent across traffic classes, transfer directions, sampling procedures, and alternative target thresholds.

The seven TCP flag-count features were:

- ECE Flag Count
- RST Flag Count
- PSH Flag Count
- CWE Flag Count
- URG Flag Count
- SYN Flag Count
- ACK Flag Count

The primary comparison was between a control model containing 50 features (M1) and an augmented model containing the same 50 features plus the seven TCP flags (M2).

Therefore, the experiments measured the incremental predictive contribution of these seven named flag-count features beyond the selected control features. They did not test whether TCP flags contain information independent of every possible traffic characteristic.

### Experimental Design

#### Datasets and Transfer Directions

The experiments used TCP traffic from the Infil1 and Infil2 datasets.

Both transfer directions were evaluated:

- Infil1 → Infil2
- Infil2 → Infil1

The analysis distinguished between two traffic classes:

- Benign
- Infiltration

For the main experiments, 20,000 observations per class were sampled from each dataset, resulting in 40,000 observations per dataset.

Five sampling seeds were used:

- 42
- 123
- 2026
- 31415
- 271828

#### Feature Configurations

Three model configurations were considered:

- **M1 — Controls:** 50 control features, excluding the seven TCP flags and selected flag-derived features.
- **M2 — Controls + TCP Flags:** the same 50 control features plus all seven TCP flag-count features.
- **M3 — TCP Flags Only:** the seven TCP flag-count features without the control features.

The raw `Flow IAT Min` feature and related Flow, Forward, and Backward IAT fields were excluded from the predictors to avoid direct target leakage.

The control feature set also excluded five additional flag-derived fields: `FIN Flag Count`, `Bwd PSH Flags`, `Fwd PSH Flags`, `Bwd URG Flags`, and `Fwd URG Flags`.

#### Model and Evaluation

The experiments used an ExtraTrees classifier with:

- 500 trees
- `min_samples_leaf = 2`
- `max_features = 1.0`
- `class_weight = balanced`

Missing values were handled using median imputation fitted on the source training data.

Five repeated stratified source-training splits were evaluated for each sampling seed. The same target evaluation observations were used when comparing model configurations within a given evaluation setting.

The primary evaluation metrics were:

- PR AUC
- ROC AUC
- Balanced Accuracy

The five sampling seeds were used to assess sensitivity to the random sampling procedure. The five source splits within each seed overlap and share the same target evaluation sample. They must therefore not be interpreted as independent experimental repetitions.

### Incremental Predictive Performance

The main pooled comparison showed a small positive contribution from adding the seven TCP flags to the 50 control features.

Mean metric differences between M2 and M1 were:
| Transfer direction | Δ PR AUC | Δ ROC AUC | Δ Balanced Accuracy |
|---|---:|---:|---:|
| Infil1 → Infil2 | +0.000766 | +0.000030 | +0.001113 |
| Infil2 → Infil1 | +0.001926 | +0.000350 | +0.001395 |

The M1 baseline already achieved very high predictive performance. Consequently, the improvements obtained by adding TCP flags were small in absolute terms.

The M3 results also showed that TCP flags alone were substantially less predictive than the broader control feature set. This indicates that the flags should be interpreted as supplementary predictors rather than as a replacement for the broader traffic representation.

### Individual Flag Importance

Permutation importance was evaluated by measuring the decrease in PR AUC after independently permuting each flag in the M2 model.

Mean PR AUC decreases were:
| Flag | Infil1 → Infil2 | Infil2 → Infil1 |
|---|---:|---:|
| ACK | 0.009693 | 0.020953 |
| PSH | 0.005440 | 0.019002 |
| ECE | 0.003923 | 0.001423 |
| URG | 0.001888 | 0.006760 |
| SYN | 0.001207 | 0.001860 |
| RST | 0.000442 | 0.001733 |
| CWE | 0.000013 | 0.000061 |

ACK and PSH had the largest permutation importance in both transfer directions. URG also showed a measurable contribution, while CWE had very low permutation importance.

The relative importance of individual flags differed between transfer directions.

Permutation importance should not be interpreted as a direct measure of independent information. Correlated or substitutable features can affect one another's measured importance, and permutation can create feature combinations that do not occur naturally in the data.

### Leave-One-Flag-Out and Group Ablation

Leave-one-flag-out experiments examined the effect of removing individual flags and selected pairs from the full M2 configuration.

Individual flag removals generally produced small and sometimes inconsistent changes in PR AUC.

The removal of the ECE/RST pair produced a more consistent decrease in PR AUC in both transfer directions in the initial experiment:

- Infil1 → Infil2: mean change of −0.000738.
- Infil2 → Infil1: mean change of −0.000581.

The removal of ACK/PSH produced a different pattern:

- Infil1 → Infil2: mean change of +0.000088.
- Infil2 → Infil1: mean change of −0.000998.

The subsequent sampling-stability experiment evaluated these two pairwise removals across five sampling seeds.

For ECE/RST removal:

- Infil1 → Infil2: mean PR AUC change of −0.000401; negative in 4 of 5 sampling seeds.
- Infil2 → Infil1: mean PR AUC change of −0.000409; negative in all 5 sampling seeds.

For ACK/PSH removal:

- Infil1 → Infil2: mean PR AUC change of +0.000069; negative in only 1 of 5 sampling seeds.
- Infil2 → Infil1: mean PR AUC change of −0.001479; negative in all 5 sampling seeds.

The within-class group-ablation experiment further demonstrated that the contribution of these pairs depends on the traffic class and transfer direction.

For Benign traffic, removing ECE/RST reduced PR AUC by 0.000968 in Infil1 → Infil2, while removing ACK/PSH reduced PR AUC by 0.002044 in Infil2 → Infil1.

For Infiltration traffic, the observed effects were smaller and less consistent. In Infil1 → Infil2, removing ACK/PSH increased PR AUC by 0.000491.

These results indicate that the predictive contribution of TCP flag groups is not uniform across traffic classes and transfer directions.

### Conditional Distribution of TCP Flags

The conditional distribution analysis examined how frequently each flag occurred in the two `Flow IAT Min` target regimes.

The observed associations were consistent across five sampling seeds.

In both datasets, the following general patterns were observed:

- ACK occurred more frequently in the high `Flow IAT Min` regime.
- SYN and URG also occurred more frequently in the high regime.
- PSH occurred substantially less frequently in the high regime.
- ECE and RST occurred less frequently in the high regime.
- CWE showed a positive association, but its overall occurrence was very rare.

These patterns remained present when the analysis was stratified by `class_label`.

For example, ACK showed a positive association with the high target regime in both Benign and Infiltration traffic in both datasets. PSH showed a negative association in all four dataset/class combinations.

The persistence of these patterns within each traffic class indicates that the pooled associations cannot be explained solely by differences in the proportions of Benign and Infiltration observations.

However, conditional association does not establish causality or independence from all other traffic features.

CWE requires particular caution: its very low frequency can produce large odds ratios even when its contribution to predictive performance is negligible.

### Within-Class Incremental Prediction

The within-class incremental prediction experiment evaluated M1 and M2 separately for Benign and Infiltration traffic.

The mean PR AUC differences between M2 and M1 across five sampling seeds were:
| Transfer direction | Traffic class | Δ PR AUC |
|---|---|---:|
| Infil1 → Infil2 | Benign | +0.001127 |
| Infil1 → Infil2 | Infiltration | −0.000195 |
| Infil2 → Infil1 | Benign | +0.002765 |
| Infil2 → Infil1 | Infiltration | +0.000706 |

For Benign traffic, the PR AUC improvement was positive in all five sampling seeds in both transfer directions.

For Infiltration traffic, the result was less uniform. The Infil1 → Infil2 direction showed a small negative mean PR AUC difference, while Infil2 → Infil1 showed a small positive mean difference.

Other metrics did not always follow the same direction as PR AUC. In particular, Balanced Accuracy decreased for Infiltration in the Infil1 → Infil2 direction.

These findings suggest that the incremental predictive contribution of TCP flags is more consistent for Benign traffic than for Infiltration traffic under the evaluated experimental conditions.

### Threshold Sensitivity

The threshold-sensitivity experiment evaluated three definitions of the binary target:

- `Flow IAT Min > 500`
- `Flow IAT Min > 1000`
- `Flow IAT Min > 2000`

The same sampled observations were reused across thresholds. The target labels and stratified source splits were recalculated for each threshold.

Mean PR AUC differences between M2 and M1 were:
| Threshold | Traffic class | Infil1 → Infil2 | Infil2 → Infil1 |
|---:|---|---:|---:|
| 500 | Benign | +0.001187 | +0.003485 |
| 500 | Infiltration | −0.002465 | +0.000481 |
| 1000 | Benign | +0.001127 | +0.002765 |
| 1000 | Infiltration | −0.000195 | +0.000706 |
| 2000 | Benign | +0.000938 | +0.002844 |
| 2000 | Infiltration | +0.000288 | +0.000596 |

For Benign traffic, the incremental PR AUC contribution remained positive at all three thresholds and in both transfer directions.

For Infiltration traffic, the result depended on the threshold and transfer direction. In particular, Infil1 → Infil2 showed negative mean PR AUC differences at thresholds 500 and 1000, but a small positive difference at 2000.

This indicates that the findings are not entirely dependent on the original threshold of 1000, although the strength and direction of the contribution vary across experimental conditions.

### Overall Interpretation

Taken together, the experiments provide evidence that the seven evaluated TCP flag-count features contain supplementary predictive information about the binary `Flow IAT Min` regime beyond the selected 50 control features.

The evidence is supported by several complementary analyses:

1. The M2 model achieved small improvements over M1 in the main pooled experiment.
2. Conditional flag distributions differed consistently between the low and high target regimes.
3. These conditional associations persisted within both Benign and Infiltration traffic.
4. Within-class prediction showed particularly consistent improvements for Benign traffic.
5. Threshold sensitivity analysis showed that the Benign contribution persisted across all three evaluated thresholds.
6. Pairwise ablation and permutation importance identified ACK, PSH, and the ECE/RST pair as potentially relevant feature groups, although their contributions varied by direction and class.

The results do not indicate that all TCP flags contribute equally. They also do not establish that each flag provides unique information independently of the other flags or the broader control features.

The most defensible conclusion is that TCP flag-count features provide a small, context-dependent incremental predictive contribution, with stronger consistency for Benign traffic and notable asymmetry in the Infiltration results.

### Limitations

- The analysis used two datasets and two transfer directions. Generalization to other datasets and network environments remains untested.
- The control feature set contained 50 selected features. The results therefore concern incremental value beyond this specific feature set, not beyond every possible traffic characteristic.
- The M1 baseline achieved very high predictive performance, leaving relatively little room for further improvement.
- The five sampling seeds assess sensitivity to random sampling, not statistical significance.
- The five source splits within each sampling seed overlap and share target evaluation observations. They are not independent repetitions.
- Permutation importance can be affected by correlations and substitutability between features.
- Pairwise ablation results depend on traffic class and transfer direction.
- The conditional distribution and odds-ratio analyses are associative, not causal.
- CWE is very rare, making its odds ratios particularly sensitive to small cell counts.
- The target is a binary threshold-based representation of `Flow IAT Min`, rather than the full continuous feature distribution.
- The threshold-sensitivity experiment recalculates target labels and stratified splits for each threshold, so the source split memberships are not necessarily identical across thresholds.

### Research Implication

The results support retaining TCP flag patterns as a relevant part of the investigation into traffic behavior and `Flow IAT Min`.

They also suggest that feature redundancy should not be evaluated solely through pairwise correlations or marginal importance. The observed class- and direction-dependent effects indicate that the contribution of TCP flags depends on the surrounding traffic representation and evaluation setting.

Further work would be required to determine whether these flag patterns contribute unique information under broader conditional controls, and whether the observed incremental predictive contribution generalizes beyond the two evaluated datasets


## Conditional Group Ablation of TCP Flags

### Objective

This experiment examined whether the incremental predictive contribution of the seven TCP flag-count features changes when different groups of control features are removed.

The objective was to investigate whether the observed contribution of TCP flags is consistent across different control-feature configurations and whether specific groups of controls affect their predictive value.

### Experimental Design

The original set of 50 control features was divided into six mutually exclusive groups:

| Feature group | Number of features |
|---|---:|
| Temporal activity | 9 |
| Packet rates | 4 |
| Packet lengths | 17 |
| Direction counts | 12 |
| TCP window | 2 |
| Bulk features | 6 |
| **Total** | **50** |

The experiment evaluated seven configurations:

- Full controls.
- Controls without bulk features.
- Controls without direction counts.
- Controls without packet lengths.
- Controls without packet rates.
- Controls without TCP window features.
- Controls without temporal activity features.

For every configuration, two models were compared:

- Without flags: the selected control features only.
- With flags: the same control features plus all seven TCP flag-count features.

The incremental contribution was calculated as:

`PR AUC with flags - PR AUC without flags`.

The evaluation covered both transfer directions, Benign and Infiltration traffic separately, and five sampling seeds. Each seed used five repeated source-training splits with paired target evaluation observations.

### Results

The following table summarizes the incremental contribution under the full 50-feature control configuration.

| Transfer direction | Traffic class | Mean PR AUC increment | Positive seeds |
|---|---|---:|---:|
| Infil1 → Infil2 | Benign | +0.001127 | 5/5 |
| Infil1 → Infil2 | Infiltration | -0.000195 | 3/5 |
| Infil2 → Infil1 | Benign | +0.002765 | 5/5 |
| Infil2 → Infil1 | Infiltration | +0.000706 | 5/5 |

The group-removal experiments revealed the following patterns.

**Infil1 → Infil2, Benign**

The incremental contribution remained positive across all six group-removal configurations and all five seeds.

The largest increments occurred after removing temporal activity (+0.001517) and TCP window features (+0.001484). This indicates that the positive contribution of TCP flags was robust to the tested control-feature removals.

**Infil1 → Infil2, Infiltration**

The incremental contribution was unstable or negative across the configurations.

The strongest negative result occurred after removing direction counts (-0.002142), followed by removing packet rates (-0.001566). The full-control configuration also showed a slightly negative mean PR AUC increment (-0.000195).

This direction and traffic class did not demonstrate a stable positive incremental PR AUC contribution.

**Infil2 → Infil1, Benign**

The contribution remained positive in all five seeds for most configurations.

The largest increment was observed after removing direction counts (+0.006790), followed by removing packet rates (+0.003683). The full-control configuration showed a smaller but consistent increment (+0.002765).

**Infil2 → Infil1, Infiltration**

The contribution remained positive across all five seeds in every tested configuration.

The largest increments occurred after removing TCP window features (+0.002836) and packet rates (+0.001895). Under the full-control configuration, the increment was +0.000706.

### Interpretation

The experiment provides three main observations.

1. **The Benign results are comparatively robust.** TCP flags consistently improved PR AUC in both transfer directions under the full-control configuration and across the tested feature-group removals.

2. **The Infiltration results are direction-dependent.** Infil1 → Infil2 did not show a stable positive contribution, whereas Infil2 → Infil1 showed a small but consistent positive contribution.

3. **The apparent contribution depends on the control-feature configuration.** Removing particular feature groups sometimes increased the measured incremental contribution of TCP flags, especially direction counts in the Infil2 → Infil1 Benign experiment.

An increased increment after removing a feature group does not prove that the removed features are redundant with TCP flags. Removing controls changes the baseline model, available interactions, and the predictive task faced by the classifier. Therefore, these differences should be interpreted as configuration-dependent model behaviour rather than direct evidence of feature redundancy.

### Limitations

- The analysis covers only two datasets and two transfer directions.
- The six groups represent the selected 50 control features and do not cover every possible traffic characteristic.
- The five sampling seeds assess robustness to sampling variation, not statistical significance.
- The five source splits within each seed overlap and are not independent repetitions.
- The results depend on the ExtraTrees model and the selected evaluation metric.
- PR AUC increments are small in the context of already high baseline performance.
- The experiment is predictive and associative; it does not establish causal relationships or statistical independence between feature groups.

### Research Implication

The conditional group-ablation results strengthen the conclusion that the incremental predictive contribution of TCP flags is context-dependent.

The most consistent contribution appears in Benign traffic, while Infiltration traffic exhibits a stronger dependence on transfer direction and control-feature configuration.

These findings support retaining TCP flag-count features in the investigation, but they do not justify treating all seven flags as equally informative or claiming that they provide independent information beyond the control features.