# Characterising High-Confidence False Positives in CIC-IDS2018 Infiltration Traffic

## Abstract

This study investigates high-confidence false-positive (FP) predictions among benign TCP flows in the CIC-IDS2018 Infiltration scenarios. The analysis compares benign flows classified as attacks with benign control flows assigned an Infiltration probability below 0.50. Particular attention is given to `Fwd IAT Min`, packet counts, and the relationship between observed feature differences and matching distance.

The experimental design combines repeated sampling, prediction-based FP selection, one-to-one matching, packet-count stratification, and dependence-aware analysis using connected components. Two model-input variants are considered: a baseline configuration and a configuration excluding `Flow IAT Min` from model input.

The results indicate that high-confidence false positives are associated with differences in several traffic characteristics, including `Fwd IAT Min` and `Bwd Packets/s`. In matched comparisons, the direction and magnitude of `Fwd IAT Min` differences vary by forward packet count. The five-packet group exhibits a consistently positive FP-minus-control difference, whereas the two-packet group behaves differently. Contrasts between the three- and five-packet groups, and between the eight- and five-packet groups, remain directionally consistent across several sensitivity analyses. However, the evidence does not establish a causal mechanism, and some packet-count groups contain relatively few independent connected components.

## 1. Research Objective

The objective is to characterise benign Infiltration flows that receive high-confidence attack predictions and to determine whether their observable traffic characteristics differ from those of benign flows assigned an Infiltration probability below 0.50.

The analysis focuses on the following questions:

1. Do high-confidence false positives differ from benign controls in selected flow-level features?
2. Do these differences remain visible after matching flows on selected traffic characteristics?
3. Does the relationship between `Fwd IAT Min` and FP status vary across exact forward packet counts?
4. Is the observed pattern associated with matching distance?
5. Are the findings robust to repeated sampling, repeated flow identities, model-input ablation, and exclusion of a large connected component?

The study is exploratory. It is designed to identify reproducible associations and potential directions for further investigation, not to establish causal explanations for model errors.

## 2. Data and Experimental Design

### 2.1 Source and target scenarios

The experiments use CIC-IDS2018 Infiltration traffic:

- **Source scenario:** Infil2, Thursday 1 March 2018.
- **Target scenario:** Infil1, Wednesday 28 February 2018.

The model is trained using source-scenario data and evaluated on target-scenario data. The analysis focuses on benign target flows and distinguishes those receiving high-confidence attack predictions from benign flows assigned an Infiltration probability below 0.50.

Only TCP traffic is retained. Labels are normalised to identify benign and infiltration observations. The target label is binary:

- `0`: Benign
- `1`: Infiltration

Exact feature-vector overlaps between source and target data are excluded before model evaluation. Target feature rows are reset to positional indexing after filtering. The saved target positions in the matching output therefore refer to this post-filtered target feature frame, not to the original Parquet row numbers.

### 2.2 Repeated sampling

Five sampling seeds are used:

`42, 123, 2024, 7, 99`

For each seed, up to 20,000 observations are sampled from each class. This produces repeated samples of benign and infiltration traffic while allowing the stability of the results to be examined across sampling choices.

The repeated samples are not independent datasets. A flow may appear in more than one seed. Consequently, seed-level repetition must not be interpreted as independent replication.

### 2.3 Model-input variants

Two model-input configurations are compared:

- **Baseline:** `baseline_all_76`
- **Ablation:** `without_flow_iat_min`, which excludes `Flow IAT Min` from the model input.

`Fwd IAT Min` remains available for the subsequent feature comparison. The ablation therefore tests whether excluding `Flow IAT Min` from model input materially changes the observed FP–control associations involving `Fwd IAT Min`.

This is a feature-input sensitivity analysis, not an independent model replication: both variants use the same underlying scenarios and sampling framework.

## 3. Prediction-Based Group Definitions

The matching analysis uses thresholds on the estimated Infiltration probability to identify two groups:

- **False-positive candidates:** benign target flows assigned an Infiltration probability of at least 0.90.
- **Benign controls:** benign target flows assigned an Infiltration probability below 0.50.

These definitions select benign observations at opposite ends of the model's estimated Infiltration-probability range. They do not constitute a comparison of all false positives against all benign observations.

Across the five seeds and two model-input variants, the number of high-confidence false positives was approximately 435–495 per run. The benign target samples contained approximately 19,834–19,848 observations, corresponding to an FP rate of approximately 2.19–2.49%.

Removing `Flow IAT Min` from model input did not materially change the overall high-confidence FP rate.

## 4. FP–Control Matching Methodology

### 4.1 Matching features

The one-to-one matching procedure uses three features:

- `Total Fwd Packets`
- `Total Backward Packets`
- `Flow Duration`

The matching features are transformed using `log1p` and scaled using `RobustScaler`. The scaler is fitted on the combined FP-candidate and control-candidate observations for each seed and model variant.

Euclidean distance in the transformed feature space is used as the matching distance.

### 4.2 Matching algorithm and caliper

The primary matching caliper is 0.25. Maximum-cardinality one-to-one matching under this caliper is performed using `scipy.optimize.linear_sum_assignment`.

Each FP candidate can be matched to at most one control, and each control can be used at most once within a matching run.

The procedure matches observations on the three specified traffic characteristics. It does not guarantee balance on every other feature.

### 4.3 Matching coverage and balance

At a caliper of 0.25, approximately 32–45% of the FP candidates were matched, depending on seed and model variant. Typical matched-pair counts were approximately 155–203 per run.

Matching substantially improved balance in `Flow Duration`. Its median absolute standardised mean difference (SMD) decreased from approximately 0.529 before matching to approximately 0.0625 after matching. The maximum post-matching SMD was approximately 0.10 in the baseline configuration and approximately 0.17 in the ablation configuration.

Four of the five seeds achieved absolute SMD values at or below 0.10 for all three matching features in both variants. Seed 123 showed recurring imbalance.

These balance statistics describe only the three matching features. They must not be interpreted as evidence of complete multivariate balance.

The caliper represents a practical compromise: a narrower caliper reduces the number of matched observations, while a wider caliper increases coverage at the cost of weaker matching quality.

## 5. Initial Feature-Level Comparisons

Before interpreting matched-pair results, unmatched FP candidates and benign controls were compared on selected features.

Three features showed recurring directional differences across all five seeds:

| Feature | Direction of FP–control difference | Median Cliff's delta (baseline, across five seeds) |
|---|---|---|
| `Active Max` | Higher among FP candidates | Cliff's delta approximately +0.208 |
| `Bwd Packets/s` | Lower among FP candidates | Cliff's delta approximately -0.281 |
| `Fwd IAT Min` | Higher among FP candidates | Cliff's delta approximately +0.341 |
The zero-value proportions also differed:

- `Active Max`: approximately 51.6% among FP candidates versus 63.6% among controls.
- `Bwd Packets/s`: approximately 26.1% among FP candidates versus 6.9% among controls.
- `Fwd IAT Min`: approximately 24.0% among FP candidates versus 4.9% among controls.

The direction of all three differences was consistent across all five sampling seeds and both model variants. For `Active Max`, Cliff's delta ranged from +0.171 to +0.225 in the baseline and from +0.169 to +0.208 in the ablation. For `Bwd Packets/s`, it ranged from -0.260 to -0.320 and from -0.228 to -0.298, respectively. For `Fwd IAT Min`, it ranged from +0.323 to +0.371 in the baseline and from +0.320 to +0.402 in the ablation. Thus, excluding `Flow IAT Min` from the model input did not reverse any of these feature-level associations.

For `Active Max`, the group medians were zero in both groups in most seed-level comparisons, despite positive Cliff's delta values. This reflects differences across the full distributions rather than necessarily a difference in their medians. The seed-level results also showed some heterogeneity, including a non-zero FP median in one baseline seed.

The seed-level Mann–Whitney tests returned small p-values for these comparisons. Given the large group sizes, repeated analyses across seeds and features, and exploratory purpose of this analysis, these p-values should not be interpreted as independent confirmatory evidence. Effect sizes and directional consistency are therefore emphasised instead.

These are unmatched exploratory associations. They may reflect differences in traffic composition and do not isolate the contribution of any individual feature to a prediction.

## 6. Matching-Distance Stratification

### 6.1 Quartile construction

Matched pairs were divided into four quartiles of matching distance separately within each seed and model variant. Quartiles were constructed using `pandas.qcut`, with duplicate boundaries handled by allowing fewer distinct bins where necessary.

The paired difference is defined as:

`Fwd IAT Min difference = FP value - control value`

A positive value means that the FP flow has a higher `Fwd IAT Min` than its matched control.

### 6.2 Observed quartile pattern

Across all ten seed-by-variant groups, Q1 had a lower median paired `Fwd IAT Min` difference than Q2–Q4. The Q1-minus-Q2–Q4 median gap was:

- Baseline: median approximately -12,367; median Cliff's delta approximately -0.3946.
- Ablation: median approximately -4,482; median Cliff's delta approximately -0.2529.

The proportion of positive paired differences was also lower in Q1:

| Configuration | Q1 positive fraction | Q2–Q4 positive fraction |
|---|---:|---:|
| Baseline | 0.2143 | 0.6911 |
| Without `Flow IAT Min` | 0.4468 | 0.6619 |
Spearman correlations between matching distance and the paired `Fwd IAT Min` difference were positive in all ten groups, ranging approximately from 0.056 to 0.392.

This pattern suggests that the observed feature difference varies with matching distance. However, it does not establish that matching distance itself explains the FP predictions.

### 6.3 Packet-count structure in Q1

A substantial part of the unusual Q1 pattern was associated with low packet counts.

For two-forward-packet flows, `Fwd IAT Min` was equal to `Flow Duration` in approximately 95.5% of FP observations and 96.1% of controls. This equality is therefore not distinctive to the FP group. It is consistent with a structural property of very short flows.

When two-packet flows were excluded, the Q1 median paired difference moved close to zero or slightly positive, with variation across seeds.

The five-packet subgroup showed a positive FP-minus-control `Fwd IAT Min` difference in most observations. However, the subgroup contained repeated flow identities and extreme values, so it required a separate dependence-aware analysis.

## 7. Dependence-Aware Analysis

### 7.1 Why connected components were necessary

The same target flow can appear in multiple sampling seeds and model variants. A flow may also be matched to different controls in different runs.

Consequently, matched-pair rows cannot be treated as independent observations. Deduplicating identical pairs alone is insufficient because different pairs may share an FP flow or a control flow.

A bipartite graph was therefore constructed:

- FP flows form one node set.
- Benign control flows form the other node set.
- Each matched pair forms an edge between its FP and control nodes.

Flow identities were reconstructed from the post-overlap-removal target feature rows using their feature-vector hashes. Connected components of this graph provide clusters of linked matched observations.

The component-level analyses aggregate repeated records before calculating group-level summaries. Bootstrap resampling is performed at the connected-component level where specified.

### 7.2 Q1 five-packet subgroup

The original Q1 five-packet subgroup contained 73 matched-pair records.

After accounting for repeated identities:

- 46 unique FP flows remained.
- 47 unique control flows remained.
- 51 unique matched pairs remained.
- The 51 pairs formed 42 connected components.

Repeated identities were present across seeds and variants. One matched-pair identity appeared across different seed records, while many repeated pair records represented the same pair across model variants.

After pair deduplication, the median `Fwd IAT Min` difference was approximately +332, with approximately 76% of pairs showing a positive difference. The median log-ratio difference was approximately +2.035, with approximately 76% positive.

Leave-one-component-out analysis kept the median `Fwd IAT Min` difference positive, ranging approximately from +290 to +342.5. A cluster bootstrap over the 42 components produced:

- `Fwd IAT Min` median 95% interval: approximately [263, 402.5].
- Positive-difference fraction 95% interval: approximately [0.632, 0.882].
- Log-ratio median 95% interval: approximately [0.724, 2.137].
- Positive log-ratio fraction 95% interval: approximately [0.623, 0.880].

These results support a positive association within this subgroup, but the subgroup remains exploratory.

### 7.3 Global connected-component analysis

The graph constructed from all matched-pair records contained:

- 1,695 matched-pair records.
- 1,470 unique matched-pair identities.
- 432 global connected components.

For the exact forward-packet-count analysis, each component was summarised within each packet-count group. This avoids allowing repeated records from a connected cluster to contribute as if they were independent observations.

The analysis focused on groups with exact equality between the FP and control `Total Fwd Packets` values.

### 7.4 Results by exact forward packet count

The following table reports component-level summaries. Each component contributes at most one median paired difference within a packet-count group.

| Forward packets | Components (IAT) | Median IAT difference | Positive IAT fraction | Components (log ratio) | Median log-ratio difference | Positive log-ratio fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 75 | -54,010 | 0.387 | 75 | 0.000 | 0.027 |
| 3 | 88 | +82 | 0.693 | 68 | +0.405 | 0.603 |
| 4 | 12 | +209.25 | 0.750 | 12 | +1.578 | 0.833 |
| 5 | 81 | +318 | 0.778 | 80 | +1.547 | 0.775 |
| 6 | 15 | +282.5 | 0.800 | 14 | +1.260 | 0.786 |
| 8 | 10 | +15.25 | 0.600 | 9 | +0.435 | 0.667 |
| 9 | 16 | +396 | 1.000 | 16 | +1.359 | 1.000 |
One-packet flows had a median IAT difference of zero and no meaningful positive log-ratio comparison. Groups with very few components, particularly four, six, and eight packets, require caution. The nine-packet group had 16 components, so its unanimous positive direction should not be interpreted as a precise population estimate.

The two-packet group is qualitatively different: its median absolute IAT difference is strongly negative, while its log-ratio differences are mostly zero. This reinforces the importance of considering packet-count structure rather than pooling all flows into one summary.

## 8. Component-Level Bootstrap and Contrasts

### 8.1 Bootstrap procedure

A global-component bootstrap was conducted with 20,000 replicates and random seed 20261105. The same global components were resampled jointly across packet-count groups so that contrasts between groups retained the dependence induced by shared flows.

The primary contrasts compared packet-count groups 2, 3, 4, 6, 8, and 9 against the five-packet group.

These intervals are exploratory component-bootstrap intervals. They do not correct for all possible sources of selection bias, model uncertainty, or dataset shift.

### 8.2 Within-group intervals

For `Fwd IAT Min`, the component-bootstrap 95% intervals included zero for the two-, four-, and eight-packet groups. The three-, five-, six-, and nine-packet groups had positive intervals.

For log-ratio differences, the two-packet group was concentrated at zero. The three- and eight-packet intervals included zero, while the four-, five-, six-, and nine-packet groups had positive intervals.

The eight-packet group illustrates why within-group and between-group comparisons must be distinguished: its interval for the group median can include zero even when its contrast against the five-packet group is different.

### 8.3 Contrasts against five packets

The nominal 95% paired contrast intervals indicated negative differences relative to the five-packet group for several packet counts.

After Bonferroni adjustment for 12 contrasts (six packet-count comparisons across two metrics), five contrasts remained outside zero:

| Contrast | Metric | Median contrast | Bonferroni-adjusted interval |
|---|---|---:|---:|
| 3 vs 5 packets | IAT difference | -232 | [-332.17, -145] |
| 8 vs 5 packets | IAT difference | -310.5 | [-2,979.68, -222] |
| 2 vs 5 packets | Log-ratio difference | -1.547 | [-2.086, -0.746] |
| 3 vs 5 packets | Log-ratio difference | -1.206 | [-3.170, -0.289] |
| 8 vs 5 packets | Log-ratio difference | -1.243 | [-3.104, -0.197] |
The absolute IAT contrast for two versus five packets did not remain outside zero after correction. Contrasts for four, six, and nine packets also did not remain outside zero for either metric.

The eight-packet IAT contrast is notable: its adjusted contrast interval excludes zero even though the eight-packet within-group interval is wide and includes zero. These are different statistical questions. The former tests the difference between the eight- and five-packet groups; the latter tests the eight-packet group against zero.

The eight-packet estimates nevertheless remain uncertain because the group contains only about ten global components.

## 9. Sensitivity Analyses

### 9.1 Leave-one-seed-out analysis

The analysis was repeated five times, excluding one sampling seed at a time. Connected components were rebuilt after each exclusion.

For both model variants and both metrics, the contrasts for three versus five packets and eight versus five packets remained negative in every leave-one-seed-out run.

This gives 5/5 directional consistency for each of these contrasts within each configuration.

The eight-packet group remained small, with approximately 6–12 components after seed exclusion. Its direction is consistent, but its precision is limited.

The absolute IAT contrast for two versus five packets was less stable and changed direction in at least one pooled leave-one-seed-out analysis. This is consistent with its failure to remain significant after the multiple-comparison adjustment.

### 9.2 Equal-seed-weighted analysis

A separate sensitivity analysis gave each seed equal weight. Within each seed, component-level medians were calculated first; seed-level summaries were then compared.

For both model variants and both metrics:

- The three-versus-five-packet contrast was negative in all five seeds.
- The eight-versus-five-packet contrast was negative in all five seeds.

This indicates that the directional pattern is not solely the result of one seed contributing a larger number of records.

However, the seed-level estimates are not statistically independent because some connected components contain flows observed in multiple seeds. Equal weighting is a sensitivity check, not a substitute for component-level inference.

### 9.3 Model-input ablation

The baseline and `without_flow_iat_min` configurations showed similar directions for the three- and five-packet groups and for the eight- and five-packet contrasts.

A joint bootstrap interaction analysis compared the contrast magnitudes between variants:

| Contrast | Metric | Baseline-minus-ablation interaction | 95% interval |
|---|---|---:|---:|
| 3 vs 5 | IAT | -14.75 | [-76, 32] |
| 8 vs 5 | IAT | -40.75 | [-105.25, 8.5] |
| 3 vs 5 | Log ratio | -0.439 | [-0.901, 0.197] |
| 8 vs 5 | Log ratio | -0.674 | [-1.103, approximately 0] |
The intervals include or touch zero. There is therefore no persuasive evidence that excluding `Flow IAT Min` from model input materially changes these contrast magnitudes.

This result should not be interpreted as proof that the variants are equivalent. The comparison is based on the same underlying data and sampling framework.

### 9.4 Exclusion of the largest connected component

The global graph contained 432 connected components. The component containing the extreme seed-2024 baseline three-packet pairs had:

- 194 flow nodes.
- 81 unique FP flows.
- 113 unique control flows.
- 202 matched-pair records.
- Observations from all five seeds and both model variants.

After excluding this entire component, the packet-count summaries changed only slightly:

| Variant | Metric | Packets | Median including component | Median excluding component |
|---|---|---:|---:|---:|
| Baseline | IAT | 3 | 106.0 | 106.5 |
| Baseline | IAT | 5 | 314.75 | 318.0 |
| Baseline | IAT | 8 | 5.5 | 5.5 |
| Baseline | Log ratio | 3 | 0.4799 | 0.4998 |
| Baseline | Log ratio | 5 | 1.8131 | 1.8340 |
| Baseline | Log ratio | 8 | 0.1950 | 0.1950 |
| Ablation | IAT | 3 | 93.0 | 94.5 |
| Ablation | IAT | 5 | 287.0 | 288.0 |
| Ablation | IAT | 8 | 18.5 | 18.5 |
| Ablation | Log ratio | 3 | 0.3900 | 0.3974 |
| Ablation | Log ratio | 5 | 1.2845 | 1.2860 |
| Ablation | Log ratio | 8 | 0.3401 | 0.3401 |
The component contributed 41 baseline and 53 ablation matched-pair records to the three-packet group, but only one record to the five-packet group in each variant and none to the eight-packet group.

The medians and positive fractions were largely unchanged after its removal. This indicates that the principal descriptive packet-count pattern is not driven by this single large component.

### 9.5 Extreme seed-2024 observations

The unusually negative equal-seed-weighted baseline three-packet IAT summary for seed 2024 was traced to two matched pairs:

- Pair 47: FP `Fwd IAT Min` 450 versus control 4,114,791.
- Pair 35: FP `Fwd IAT Min` 411 versus control 81,107.

The corresponding FP-minus-control differences were -4,114,341 and -80,696.

The differences remained substantial after normalisation by `Flow Duration`. Thus, the extreme result is not simply a consequence of comparing flows with different overall durations.

These pairs are connected transitively to a much larger component through reused flow identities across seeds and variants. Their presence explains the extreme seed-level summary, but exclusion of the entire component leaves the overall packet-count medians nearly unchanged.

## 10. Limitations and Threats to Validity

Several limitations affect the interpretation of these findings.

1. **Prediction-based selection.** FP candidates and controls are selected using thresholds on the model's estimated Infiltration probability. Results therefore describe selected high-confidence groups, not all benign target traffic.

2. **Partial matching balance.** Matching uses only forward packet count, backward packet count, and flow duration. Other traffic characteristics may remain imbalanced.

3. **Limited matching coverage.** Only approximately 32–45% of FP candidates were matched at the primary caliper.

4. **Repeated observations.** The same flows can appear across seeds and model variants. Connected-component analysis reduces pseudoreplication, but the resulting clusters can still be large and heterogeneous.

5. **Small packet-count groups.** Some exact packet-count strata contain few independent components, particularly the eight-packet group. Estimates for these groups are uncertain.

6. **Feature distributions and extreme values.** IAT-related features are highly skewed. Medians and log-ratios provide complementary summaries but do not remove all sensitivity to unusual traffic patterns.

7. **Model and dataset dependence.** The findings concern a particular source-to-target scenario configuration and the evaluated model variants. They should not automatically be generalised to other datasets, scenarios, or model architectures.

8. **Exploratory analysis.** Multiple feature comparisons, packet-count strata, and sensitivity checks were investigated. Bonferroni adjustment was applied to the specified set of 12 packet-count contrasts, but it does not account for every exploratory decision made during the broader analysis.

9. **No causal identification.** The observed associations do not establish that `Fwd IAT Min`, packet count, or any other feature causes a benign flow to be classified as an attack.

## 11. Discussion

The results suggest that high-confidence false positives in the evaluated Infiltration target scenario are not characterised by one uniform feature pattern.

Unmatched comparisons show recurring differences in `Active Max`, `Bwd Packets/s`, and `Fwd IAT Min`. After matching on selected traffic characteristics, the relationship between `Fwd IAT Min` and FP status varies substantially across exact forward packet counts.

The five-packet group has a consistently positive component-level FP-minus-control `Fwd IAT Min` difference. The three-packet group also tends to be positive, but its contrast against the five-packet group is negative. The eight-packet group has a lower median than the five-packet group, although its small number of components limits precision. Two-packet flows behave differently and should not be combined indiscriminately with larger packet-count groups.

The dependence-aware analyses strengthen the descriptive interpretation. The three- and eight-packet contrasts remain directionally consistent across leave-one-seed-out and equal-seed-weighted checks. Removing `Flow IAT Min` from model input does not produce a clear change in the contrast magnitudes. Excluding the largest connected component also leaves the principal medians almost unchanged.

Taken together, these findings support a packet-count-stratified description of FP–control differences. They do not support a simple claim that one IAT feature alone explains the false positives. The pattern is more appropriately understood as an association between prediction errors and combinations of flow characteristics that differ across packet-count groups.

## 12. Conclusions

This study examined high-confidence benign false positives in CIC-IDS2018 Infiltration traffic using repeated sampling, one-to-one matching, exact packet-count stratification, and connected-component-aware sensitivity analyses.

The main findings are:

- High-confidence FP rates were approximately 2.19–2.49% across the evaluated samples.
- Unmatched FP candidates showed recurring differences in `Active Max`, `Bwd Packets/s`, and `Fwd IAT Min`.
- Matching improved balance on the selected matching features but covered only a subset of FP candidates.
- The relationship between `Fwd IAT Min` and FP status varied by exact forward packet count.
- Three-versus-five and eight-versus-five packet-count contrasts remained directionally consistent across multiple sensitivity analyses.
- The principal descriptive results were not materially changed by excluding the largest connected component.
- Excluding `Flow IAT Min` from model input did not show a persuasive effect on the examined contrast magnitudes.
- Some packet-count groups remain small, and the findings are exploratory rather than causal.

The evidence supports further investigation of packet-count-dependent traffic patterns in false-positive predictions. It does not establish a causal explanation or justify changing the production model on its own. Any future model modification should be evaluated separately using a carefully controlled validation design.

---

## Reproducibility Notes

The analysis uses the following principal settings:

| Setting | Value |
|---|---|
| Source scenario | Infil2, 1 March 2018 |
| Target scenario | Infil1, 28 February 2018 |
| Protocol | TCP |
| Sampling seeds | 42, 123, 2024, 7, 99 |
| Maximum sample per class | 20,000 |
| FP Infiltration-probability threshold | 0.90 |
| Benign-control Infiltration-probability threshold | 0.50 |
| Matching features | Total Fwd Packets, Total Backward Packets, Flow Duration |
| Matching transformation | `log1p` followed by `RobustScaler` |
| Primary matching caliper | 0.25 |
| Matching algorithm | Maximum-cardinality one-to-one assignment |
| Bootstrap replicates | 20,000 |
| Bootstrap seed | 20261105 |
| Model variants | Baseline; without `Flow IAT Min` in model input |
Primary implementation and output locations:

- Matching implementation: `src/prediction/real_data/match_infiltration_fp_controls.py`
- Matching results: `reports/behavior_relabeling_v2/fp_control_matching/`
- Sampling implementation: `src/prediction/real_data/evaluate_tcp_sampling_stability.py`

All reported values should be interpreted in the context of these implementation settings and the corresponding saved experiment outputs.
