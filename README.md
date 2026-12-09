# Does photoplethysmography measure arterial stiffness beyond age? — analysis code

Code accompanying: Ghamari M, Pilevar Abrisham K, Xu Y, Alipour K, Tarvirdizadeh B. *Does photoplethysmography measure
arterial stiffness beyond age? A validation framework from simulated pulse waves to seven real cohorts.* Submitted to IEEE Access.


Licence: MIT (see `LICENSE`).

## Contents

| Folder | What it contains |
|---|---|
| `analysis/` | Feature extraction (`ppg_features.py`), cohort builders and every statistical analysis, numbered in run order (`21_…` to `59_…`), plus `60_number_audit.py` |
| `deep_learning/` | Re-implementations of the twelve published models (`reproduce_published.py`), simulation-to-real transfer (`sim2real.py`, `fewshot_v2.py`), and the first deep-learning experiment (`train_dl.py`, `train_learning_curve.py`) |
| `figures_tables/` | Scripts that draw every figure and write every table directly from `results/` |
| `docs/` | `related_work.md`: the summary table of related work referred to in Section I of the paper |
| `results/` | Aggregate numerical outputs behind the tables and figures (correlations, increments, confidence intervals, pooled estimates). No participant-level data from any real cohort is included |

## Data

No real participant data is redistributed. Obtain each dataset from its source under its own terms:

| Dataset | Source | Access |
|---|---|---|
| Pulse Wave Database (PWDB) | Charlton et al. 2019, Zenodo | Open (CC BY) |
| Hefei cohort | Li et al. 2022 (wrist-PPG features, Complior cfPWV) | From the original investigators |
| MCD-rPPG | Egorov et al. 2025 | Per dataset licence |
| PPG-BP | Liang et al. 2018, figshare | Open |
| VitalDB | Lee et al. 2022 (`vitaldb` Python package) | Open, per VitalDB terms |
| NUS fingertip PPG | Yilmaz et al. 2026 | Per dataset licence |
| Aurora-BP | Mieloszyk et al. 2022 (Microsoft Research) | Data-use agreement; analyses run only on the corresponding author's computer |

Simulated (PWDB-derived) feature tables in `results/` may be redistributed under the PWDB licence.

## Reproducing the paper

1. Install the packages in `requirements.txt`.
2. Download the datasets above and set the paths given in each script's usage line.
3. Run the `analysis/` scripts in numerical order; the deep-learning scripts need a GPU.
4. Run `figures_tables/make_figs.py` and `make_figs_v6.py` (usage lines at the top of each) and the `make_tab_*.py` scripts.
5. Run `analysis/60_number_audit.py results <manuscript-source-dir>`: it recomputes 53 key numbers in the main text
   from `results/` and checks them against the manuscript (all 53 matched at submission).

Figures 2, S2, S4 and S8 plot participant-level values and can be regenerated only with access to the corresponding
cohort data. Aurora-BP scripts (`45_`, `47_`, `48_`, `57_`) must be run where the Aurora-BP data are held.

Fixed random seeds are set in each script. Deep networks were trained with three seeds; results are averaged as described
in the paper.

## Revision analyses (resubmission)

| Script | Output in `results/` | Manuscript |
|---|---|---|
| `revision/63_audit_age_range.py` | `audit_age_range.csv` | Supplementary Table S19; Section III-C |
| `revision/64_hefei_primary_age_range.py` | `hefei_primary_age_range.csv` | Supplementary Table S18; Section III-A |
| `revision/65_hefei_agreement_by_range.py` | `hefei_agreement_by_cfpwv_range.csv` | Supplementary Table S9; Section III-A |
| `analysis/61_hefei_feature_comparability.py` | `hefei_feature_comparability*.csv` | Supplementary Table S5 and Section S4.2 (Table S17 itself is descriptive); Section IV-B |

`63_` reads the per-recording model outputs written by `deep_learning/reproduce_published.py` (three seeds) and
`analysis/33_repro_feature_models.py`; `64_` and `65_` read `hefei_li_features.csv` and `sim_li_features.csv` (the Hefei
table is available from the original investigators).

## Where each principal result comes from

| Result | Script(s) | Output |
|---|---|---|
| Table 2, Figure 2 (Q1, increment over age and demographics) | `analysis/24_matched_unified.py`, `28_tab_primary.py`, `62_bland_altman_proportional_bias.py` | `unified_matched.csv`, `hefei_bland_altman.csv` |
| Figure 3, Tables S6, S7 (ageing signature) | `37_external_cohorts.py`, `41_signature_robustness.py`, `52_sex_stratified.py` | `feature_age_four_cohorts.csv`, `signature_*.csv`, `sex_*.csv` |
| Table 3, Figure 4 (vascular-age gap) | `56_`–`59_` | `age_gap_*.csv`, `vascular_age_gap_associations.csv` |
| Figure 5, Table S10 (Aurora-BP morphology) | `45_`, `47_`, `48_`, `46_`, `49_` | `aurora_feature_age_summary_*.csv`, `aurora_sensitivity_*.csv` |
| Table 4, Figure 6, Tables S14–S16 (audit) | `deep_learning/reproduce_published.py`, `33_`, `39_audit_table.py`, `50_` | `audit_all_models.csv`, `pwdb_factorial_*.csv` |
| Figure 7, Tables S11–S13 (transfer) | `deep_learning/sim2real.py`, `fewshot_v2.py`, `53_`, `54_` | `fewshot_*.csv`, `cross_cohort_summary.csv` |

## Environment and seeds

Python 3.13 with the pinned versions in `requirements.txt` (deep learning: PyTorch with CUDA). Random seeds are fixed in
every script (cross-validation folds `random_state` = repeat index; bootstraps `numpy.random.default_rng` with the seed
stated at the top of each script; deep networks seeds 0, 1 and 2). XGBoost results can differ in the third decimal
across library versions and hardware.

## Citation

If you use this code, please cite the paper above (full reference to be added on publication).
