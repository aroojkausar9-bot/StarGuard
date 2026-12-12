# StarGuard: Early Detection of Coordinated Fake-Star Campaigns on GitHub

**Full report:** [docs/StarGuard_Final_Report.pdf](docs/StarGuard_Final_Report.pdf)

**Research question.** How early can a coordinated fake-star campaign on a GitHub repository be flagged, using only the public stars visible in the first hours or days after the repository's first star?

StarGuard is a semester research project. It builds a leak-free evaluation pipeline on GitHub event data, compares a timing and account-behaviour model against simple baselines, and documents where the approach works and where it does not.

> **Status: research prototype.** The labels are StarScout's *suspected* campaigns, not confirmed fraud, and the data window is small (167 days). Please read [Limitations](#limitations) before using any number from this repository.

---

## Contents

- [Key findings](#key-findings)
- [Data](#data)
- [Method](#method)
- [Repository layout](#repository-layout)
- [Big Data techniques used](#big-data-techniques-used)
- [Notebooks](#notebooks)
- [How to run](#how-to-run)
- [Results](#results)
- [Limitations](#limitations)
- [References](#references)
- [Authors](#authors)

---

## Key findings

**What works**

- Across five checkpoints (1 h, 6 h, 24 h, 72 h, 7 d), a gradient-boosting model on timing and account-behaviour features achieves a higher average PR-AUC than the best simple baseline in a walk-forward test (0.489 / 0.521 / 0.570 at 1 h / 24 h / 7 d, against 0.421 / 0.487 / 0.489 for star count).
- In the later-period test, removing features that drift over time and expressing each feature relative to repositories that started in the same week raises PR-AUC from 0.410 / 0.418 to 0.533 / 0.545 (24 h / 7 d; a random scorer scores 0.339).
- In a walk-forward deployment simulation, the logistic-regression model catches 18 of 32 low-activity campaigns (56 %) within 7 days at a realised false-alarm rate of about 0.8 %. The StarScout-style rule catches more of this subgroup (20 of 32, 63 %, at 0.6 %), and the gradient-boosting model fewer (15 of 32, 47 %).
- MinHash LSH recovers 98.6 – 99.8 % of the account-overlap links found by an exact join.

**What does not work yet**

- Star count alone still ranks slightly higher than StarGuard on PR-AUC in the later-period test (0.584 / 0.566 against 0.533 / 0.545).
- In the walk-forward ranking test, of 21 head-to-head comparisons with the baselines, 3 significantly favour our models, 6 significantly favour a baseline and 12 are inconclusive. The advantage in the averages is **not** statistically established.
- Recall at a strict 1 % false-alarm target is low (about 2 % in the deployment simulation). Lockstep campaigns, which make up almost all test-period positives, are hard to detect with the available data.

---

## Data

| Item | Value |
|---|---|
| Source | GH Archive star events (`WatchEvent`), extracted with BigQuery |
| Period | 16 Feb – 31 Jul 2024 (167 days) |
| Star events | 35,892,999 |
| Size | about 0.95 GiB stored (Parquet); 49.1 GiB scanned in BigQuery |
| Cohort | 22,032 repositories (at least 50 stars within 14 days of their first star) |
| Positives | 2,453 (11.1 %): 2,165 lockstep, 262 low-activity, 26 both |
| Positives in July | 2,144 of 2,453 (87 %) |
| Reference labels | StarScout's released lists of suspected campaigns |

**Splits (later-period test).** 15,260 repositories for training, 2,385 for validation (6–11 July) and 1,895 for the test (12–17 July); 2,349 fall in an embargo gap and 143 were purged to keep the periods apart. The test set has 643 positives, 642 of them lockstep.

The raw data is not included in this repository. External sources: [GH Archive](https://www.gharchive.org/), [StarScout replication package](https://zenodo.org/records/17009694), [cresci-rtbust-2019](https://doi.org/10.5281/zenodo.2653138). Notebook 01 rebuilds it from BigQuery and writes it to Google Drive.

---

## Method

Models see only the stars available at a **cutoff** after a repository's first star (1 h, 6 h, 24 h, 72 h or 7 d). Four feature groups are computed:

| Group | Meaning |
|---|---|
| A | Timing: how quickly and in what pattern stars arrive |
| B | Account behaviour: what kind of accounts give the stars |
| C | Graph evidence: accounts that star the same repositories (MinHash LSH) |
| D | Compression-based similarity of star sequences (NCD) |

Baselines: star count, a burst-of-stars rule, and a StarScout-style low-activity rule.

**Evaluation protocols**

- **Later-period test (chronological):** trained on earlier months, tested on the final days of data.
- **Walk-forward ranking (P3):** retrained for each of three test windows covering the last 12 entry days, with a 7-day embargo.
- **Walk-forward deployment simulation:** retrained for each of three test weeks (6,975 repositories, 2,163 campaigns) with a 14-day label delay; the alarm threshold is calibrated on the most recent 14 labelled days.

Metrics: PR-AUC (main), recall at a calibrated false-alarm rate (always reported together with the realised false-alarm rate), F1, and owner-clustered bootstrap confidence intervals.

**"StarGuard" in the final notebook (15, step S4).** A logistic regression on timing and account-behaviour features, from which three features that drift over time are removed, and in which each feature is replaced by its percentile rank among repositories that started in the same week. It is trained on the training period plus the first part of the validation period. The walk-forward results used the same feature families *before* these two refinements and are not directly comparable with the later-period scores.

---

## Repository layout

| Path | Contents |
|---|---|
| `src/` | PySpark preprocessing pipeline and BigQuery extraction script |
| `notebooks/` | Full experiments, with saved outputs |
| `results/` | Result tables and figures |
| `docs/` | Project report and proposal |

## Big Data techniques used

| Technique | Where |
|---|---|
| Spark DataFrames, Spark SQL and window functions over 35.9 M events | notebook 01, `src/spark_pipeline.py` |
| MinHash LSH approximate similarity join (Spark MLlib) | notebooks 04, 13, 14 |
| Distributed classification with Spark MLlib (logistic regression, GBT) | notebooks 01, 07 |
| Distributed per-repository computation with grouped pandas functions | notebooks 01, 03 |
| Columnar, day-partitioned Parquet storage | notebook 01 |

---

## Notebooks

The notebooks are in `notebooks/`. Run them in order inside Google Colab. All notebooks share one setup cell that mounts Google Drive and defines the paths.

| Notebook | Purpose |
|---|---|
| `01_data_ingestion_cohort_and_label_join` | BigQuery extraction, cohort construction, StarScout label join, splits |
| `02_baselines_starscout_low_activity` | Star-count, burst and StarScout-style low-activity baselines |
| `03_reproduction_compression_ncd` | Reproduction of the compression-based method on Twitter bot data (F1 0.70; the paper reports about 0.84) |
| `04_graph_evidence_minhash_lsh` | Account-overlap graph evidence with MinHash LSH |
| `05_leakage_audit_account_features` | Leakage audit of the feature tables and baselines |
| `06_lockstep_lite_reproduction` | Lockstep-lite detector (negative result: near chance) |
| `07_main_evaluation_chronological` | Main chronological evaluation |
| `08_robustness_rolling_and_expanding_windows` | Rolling and expanding window robustness |
| `09_hypothesis_tests_mllib` | Hypothesis tests, logistic-regression models |
| `10_diagnostics_label_shift_and_grouped_cv` | Label-shift diagnostics and owner-grouped cross-validation |
| `11_hypothesis_tests_gbt` | Hypothesis tests, gradient-boosting models |
| `12_practical_detection_calibrated_thresholds` | Calibrated thresholds, alert budgets, detection delay (includes the A+B gradient-boosting model) |
| `13_scaling_study_spark_lsh` | Runtime and memory scaling, LSH vs exact join |
| `14_negative_result_ring_mate_and_reputation` | Ring-mate and reputation features (negative result), LSH crossover test |
| `15_fixed_pipeline_stepwise` | Stepwise fixed pipeline (S0 to S7); **S4 is the final StarGuard model** |
| `16_results_figures` | Figures and summary tables |

Steps in notebook 15: S0 original model; S1 recent validation data added to training and late calibration; S2 balanced logistic regression (no change, because the earlier model was already balanced); S3 drifting features removed; **S4 week-relative features (final)**; S5 lockstep and low-activity positives balanced; S6 high-confidence labels only; S7 blend with star count (weight chosen on validation was 0).

---

## How to run

**Notebooks (these produced the reported numbers)**

1. Open a notebook in Google Colab (Runtime > Run all) and approve the Google Drive prompt.
2. Data is read from and written to `/content/drive/MyDrive/StarGuard/data`. Set `STARGUARD_DATA_DIR` to use another folder.
3. Run notebook 01 first. Set `PROJECT_ID` to your own Google Cloud project; it needs BigQuery access to the public GH Archive dataset. It does a dry run and caps scanned bytes at 150 GiB.
4. Later notebooks read the Parquet files written by earlier ones.

**Scripts (condensed command-line version of the pipeline)**

```bash
pip install -r requirements.txt            # Java 17 or 21 is also required
python src/extract_gharchive.py --project YOUR_GCP_PROJECT --out data/events --run
spark-submit src/spark_pipeline.py --events data/events --out out \
    --entry-start 2024-03-01 --entry-end 2024-07-18
```

The scripts cover extraction, cohort construction, group A/B features and MinHash LSH. The Spark script was checked on a small synthetic sample only; the BigQuery script has not been re-run.

Results are in `results/` as CSV files and figures.

---

## Results

### Later-period test (643 positives of 1,895 repositories)

| Method | F1, 24 h | F1, 7 d | PR-AUC, 24 h | PR-AUC, 7 d |
|---|---|---|---|---|
| Flag every repository | 0.507 | 0.507 | 0.339 | 0.339 |
| Baseline: star count | 0.530 | 0.520 | 0.584 | 0.566 |
| Baseline: burst within one hour | 0.521 | 0.519 | 0.547 | 0.559 |
| **StarGuard** | 0.499 | 0.535 | 0.533 | 0.545 |

About a third of test repositories are campaigns, so flagging everything already scores an F1 of 0.507. F1 is a sanity check; PR-AUC is the main score.

### Walk-forward ranking, PR-AUC (P3)

| Method | 1 h | 6 h | 24 h | 72 h | 7 d |
|---|---|---|---|---|---|
| Baseline: star count | 0.421 | 0.460 | 0.487 | 0.495 | 0.489 |
| Baseline: burst rule | 0.421 | 0.430 | 0.440 | 0.442 | 0.445 |
| StarGuard (gradient boosting, earlier feature set) | 0.489 | 0.487 | 0.521 | 0.561 | 0.570 |

In the top 2 % of the ranking at 7 d, star count still does better than our models (recall 4.6 % against 3.4 %).

### Recall at a strict false-alarm limit (target about 1 %)

| Setting | Recall, 24 h | Recall, 7 d | Wrongly flagged, 24 h | Wrongly flagged, 7 d |
|---|---|---|---|---|
| **Later-period test** | | | | |
| StarGuard | 9.8 % | 19.4 % | 1.6 % | 3.9 % |
| Burst rule | 4.2 % | 4.2 % | 0.1 % | 0.1 % |
| Star-count baseline | 5.1 % | 6.2 % | 0.2 % | 0.7 % |
| **Deployment simulation (walk-forward, 14-day delay)** | | | | |
| StarGuard (gradient boosting) | 2.2 % | 2.4 % | 0.6 % | 0.8 % |
| StarScout-style rule | 0.8 % | 1.0 % | 0.5 % | 0.6 % |
| Burst rule | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| Star-count baseline | 0.1 % | 0.4 % | 0.0 % | 0.1 % |

The methods are **not** compared at the same false-alarm rate: StarGuard realises 1.6 % and 3.9 % false alarms in the later-period test, while the baselines realise 0.1 – 0.7 %. Part of StarGuard's recall gain therefore comes with extra false alarms, and a matched-false-alarm comparison has not yet been done.

---

## Limitations

- **Data window.** 167 days, with 87 % of positives in July. The original StarScout study used complete histories and over 20 TB; this project stored about 0.95 GiB.
- **Label mix.** Training positives are mostly low-activity; 642 of the 643 test positives are lockstep campaigns.
- **Lockstep detection.** On a free two-core machine the account-graph detector looked back only 7 days and sampled up to 2,000 accounts per day, and was not reliable.
- **Short calibration period.** Validation covers only 5 days (6–11 July), so thresholds transfer poorly (a realised false-alarm rate of 3.9 % at 7 d against a 1 % target).
- **Suspected labels.** Results measure agreement with StarScout, not with confirmed fake stars.
- **Post-hoc configuration.** The pre-declared chronological test came first, and the A+B logistic-regression model scored below both baselines (PR-AUC 0.410 / 0.418). The final StarGuard configuration was designed afterwards, with knowledge of the test-period composition and after viewing test-period results for each step, so the later-period numbers are indicative, not confirmatory.
- **Leakage audit scope.** The audit covers the feature tables and baselines. It predates the week-relative normalisation, which ranks each repository against others that started in the same calendar week, including some that started later. No labels are involved, but this information would not be available when scoring in real time, and this step has not been audited.
- **Scalability.** MinHash LSH was not faster than the exact join on blocks of up to about 19,000 accounts. Its advantage is expected on larger graphs, which were not measured.

---

## References

1. H. He, H. Yang, P. Burckhardt, A. Kapravelos, B. Vasilescu, and C. Kästner, "Six million (suspected) fake stars on GitHub: A growing spiral of popularity contests, spam, and malware," ICSE 2026. https://doi.org/10.1145/3744916.3764531
2. T. Galloway, K. Valakuzhy, K. Antonakakis, and F. Monrose, "Beyond the stars: Multimodal detection of scams on GitHub," USENIX Security 2026. https://www.usenix.org/conference/usenixsecurity26/presentation/galloway
3. Y. Cheng, X. Zhang, J. Yu, S. Ma, C. Shen, and Y. Liu, "Weaponizing the commons: A taxonomy and detection framework of abuse on GitHub," arXiv:2604.17909, 2026. https://arxiv.org/abs/2604.17909
4. E. Loru, N. Di Marco, M. Cinelli, and W. Quattrociocchi, "A compression-based approach to detecting automated and coordinated behavior on social media," ACM TKDD 20(2), Art. 24, 2026. https://doi.org/10.1145/3778356

---

## Authors

Arooj Kausar and Syeda Kisaa Fatima

## License

The data comes from GH Archive and StarScout's released labels, which have their own terms.
