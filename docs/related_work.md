# Related work: summary table

Companion to Section I of the paper. Each row lists the study, the signals it used, its reference (target) measure, whether the
evaluation used simulated or measured data, and how it relates to this work. Reference numbers follow the paper's bibliography.

## Models trained and tested on the simulated Pulse Wave Database (PWDB)

PWDB (Charlton et al. 2019 [11], [12]) contains 4,374 virtual adults from a one-dimensional haemodynamic model. Across the
studies below, the reported coefficient of determination for cfPWV ranged from 0.90 to 0.996; vascular-age classification was
reported with similar accuracy. All twelve models from our own studies are re-implemented and audited in this repository
(`deep_learning/reproduce_published.py`).

| Study | Signals | Reference | Data | Relevance |
|---|---|---|---|---|
| Bahloul et al. 2021 [13] | Simulated PPG (multilayer perceptron) | Model cfPWV | Simulated only | Simulation-trained cfPWV estimator |
| Vargas Garcia et al. 2022 [14] | Simulated PPG spectrogram images | Model cfPWV | Simulated only | Simulation-trained cfPWV estimator |
| Vargas et al. 2023 [15] | Simulated peripheral pulse-wave spectrograms | Model PWV | Simulated only ("an in silico study") | Simulation-trained PWV estimator |
| Pilevar Abrisham et al. 2024 (SIVP) [16] | Simulated PPG (CNN–BiLSTM–attention) | Model cfPWV | Simulated only | Our model; audited (Q3) |
| Pilevar Abrisham et al. 2024 (EMBC) [17] | Simulated PPG spectrograms (deep networks) | Model cfPWV | Simulated only | Our models; audited (Q3) |
| Pilevar Abrisham et al. 2025 (IEEE Access) [18] | Simulated PPG features (gradient boosting) | Model cfPWV | Simulated only | Our model; audited (Q3) |
| Pilevar Abrisham et al. 2023 (ICCIA) [19] | Simulated PPG (LSTM) | Age group (vascular age) | Simulated only | Our model; audited (Q3) |
| Pilevar Abrisham et al. 2023 (ICRoM) [20] | Simulated PPG features (machine learning) | Age group (vascular age) | Simulated only | Our models; audited (Q3) |
| Pilevar Abrisham et al. 2025 (IET WSS) [21] | Simulated PPG and spectrograms (MLP, CNN, VGG-16) | Age group (vascular age) | Simulated only | Our models; audited (Q3) |

## Simulation-to-real transfer and generalisation

| Study | Signals | Reference | Data | Relevance |
|---|---|---|---|---|
| Jin et al. 2021 [22] | Radial pressure wave (machine learning) | cfPWV | Simulated and measured | Accuracy fell from R² ≥ 0.98 in simulation to 0.49 in real participants |
| Charlton et al. 2018 [23] | Finger PPG stiffness indices | Aortic stiffness | Simulated and measured | Finger-PPG indices respond to cardiac and vascular properties other than aortic stiffness |
| Moulaeifard et al. 2025 [24] | PPG (deep learning) | Blood pressure | Measured, several datasets | Accuracy is lower on external datasets than in-distribution |
| Zech et al. 2018 [25] | Chest radiographs (deep learning) | Pneumonia | Measured, several hospitals | Generalisation of deep-learning models across institutions |
| Charlton et al. 2022 (VascAgeNet review) [26] | PPG | Vascular age | Review | It is not yet clear which pulse-shape measures best assess vascular age |
| Tobin et al. 2017 [49] | Simulated images (robotics) | — | Simulated to real | Domain randomisation, used in our transfer experiments |

## Real-data PPG estimators of arterial stiffness and vascular ageing

| Study | Signals | Reference | Data | Relevance |
|---|---|---|---|---|
| Li et al. 2022 [29] | Wrist PPG features with demographics (XGBoost) | Measured cfPWV (Complior) | Measured | Source study of the Hefei cohort used for Q1 |
| Sun et al. 2022 [30] | Smartwatch PPG | Measured cfPWV | Measured | High reported agreement; demographic-only baseline not reported |
| Ho et al. 2025 [31] | Wrist PPG and ECG | Measured brachial–ankle PWV | Measured | Real-data estimator; demographic-only baseline not reported |
| Hellqvist et al. 2024 [32] | Finger PPG features (machine learning) | Measured aortic stiffness | Measured | Finger-PPG features alone |
| Wang et al. 2026 [33] | Smartwatch PWV algorithm | Cardiovascular risk | Measured | Commercial algorithm that integrates age, sex and BMI |
| Nie et al. 2025 [34] | PPG ("PPG age") | Age; hypertension and outcomes | Measured, large cohort | PPG age gap associated with hypertension and outcomes |
| Xie et al. 2026 [35] | Smartwatch PPG (ECG-guided pretraining) | Heart age; PWV | Measured | PPG-derived age associated modestly with PWV |
| Li et al. 2025 (IF-ASS) [36] | PPG | Arterial-stiffness screening | Measured | New interpretable estimator rather than a transfer test |
| Tamborini et al. 2026 (PulseAI) [37] | Cuff waveforms | Augmentation index | Measured | New estimator rather than a transfer test |

The datasets analysed in this work (PWDB, Hefei, MCD-rPPG, PPG-BP, VitalDB, NUS fingertip PPG and Aurora-BP) are listed in the
repository README and in Table 1 of the paper.
