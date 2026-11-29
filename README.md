# TRIAGE: Risk-Controlled Escalation for Human-in-the-Loop Network Intrusion Detection

Code to reproduce the results of the article *TRIAGE: Risk-Controlled Escalation for Human-in-the-Loop Network Intrusion Detection*.

TRIAGE is a three-tier intrusion detection cascade. A fast random-forest filter resolves most flows. Its escalation threshold is chosen by a distribution-free risk-control procedure (Hoeffding–Bentkus bound with fixed-sequence testing), so the risk of auto-clearing attacks is bounded in finite samples (see *What the Stage-1 guarantee controls* below). Escalated flows go to a gradient-boosted classifier that returns a conformal set of candidate attack classes, and ambiguous flows are sent to a human analyst under an explicit review budget.

## Quick start

**Google Colab (recommended):** open `triage_ids.ipynb` in Colab and choose *Runtime → Run all*. Nothing else is needed: the notebook installs its packages and downloads both datasets itself. No Google Drive is used.

**Locally:**

```bash
pip install -r requirements.txt
python triage_ids.py                 # downloads the data, then runs every experiment
python triage_ids.py --fnr-only      # only the Stage-1 FNR-control experiment (Table 7, ~1 h)
python analysis.py triage_results    # effect sizes and coverage tables reported in the article
python make_figures.py triage_results  # redraws Figs. 2-6 into triage_results/paper_figures/
```

**Fast checks:** in the notebook, set `SMOKE_TEST = True` (synthetic data, about 1 minute) or `QUICK = True` (real data, one seed instead of six).

## What the Stage-1 guarantee controls

Let s(x) be the Stage-1 uncertainty, ŷ₁ the Stage-1 prediction, λ the escalation threshold (a flow is auto-cleared when s(x) ≤ λ) and π the attack prevalence. Two risks can be controlled, selected by `CONFIG["risk_type"]`:

| `risk_type` | Quantity bounded by δ | Meaning | Used for |
|---|---|---|---|
| `"unconditional"` (default) | R(λ) = P(y = 1, ŷ₁ = 0, s(x) ≤ λ) | share of **all flows** that are attacks auto-cleared as benign by Stage 1 | the article's main results (Tables 2–6) |
| `"fnr"` | FNR₁(λ) = P(ŷ₁ = 0, s(x) ≤ λ \| y = 1) = R(λ)/π | share of **attacks** auto-cleared as benign by Stage 1 (the false-negative rate contributed by Stage 1); calibrated on the attack flows only | the article's Table 7 (`fnr_control_main`) |

In both cases P(risk(λ̂) ≤ δ) ≥ 1 − γ under exchangeable calibration and test data. R depends on attack prevalence (about 64% in UNSW-NB15, typically below 1% in operational networks), so an unconditional target δ corresponds to a Stage-1 FNR of δ/π; FNR₁ does not depend on prevalence. Neither is the end-to-end false-negative rate of the cascade, which also includes errors made by Stage 2 on escalated flows. Every record stores both test-set quantities (`test_stage1_risk_unconditional`, `test_stage1_fnr`).

## Data

Both datasets are public. `prepare_data()` downloads them, checks row counts, column counts and required columns, and writes SHA-256 checksums of every input file to `triage_results/data_manifest.json`.

| Dataset | Official source | Mirror used for automatic download | Expected size |
|---|---|---|---|
| UNSW-NB15 (official partition CSVs) | https://research.unsw.edu.au/projects/unsw-nb15-dataset | Hugging Face `Mireu-Lab/UNSW-NB15` | training-set 82,332 rows, testing-set 175,341 rows, 45 columns |
| CIC-IDS2017 (MachineLearningCSV, 8 files) | https://www.unb.ca/cic/datasets/ids-2017.html | Hugging Face `c01dsnap/CIC-IDS2017` | 2,830,743 rows, 79 columns |

The official UNSW-NB15 download is a SharePoint folder that scripts cannot reach, so a mirror is used, pinned to a fixed revision. If you already have the official files, put them in `data/UNSW-NB15/` and `data/CIC-IDS2017/` (same file names) and nothing is downloaded. They are verified in the same way.

**UNSW-NB15 partition files.** The files are used by name: `UNSW_NB15_training-set.csv` is the official training partition and `UNSW_NB15_testing-set.csv` the official test partition. In the distributed copies the training-set file holds 82,332 records and the testing-set file 175,341, the reverse of the dataset documentation. The loader checks these counts.

Please cite the dataset authors if you use the data:
- N. Moustafa and J. Slay, "UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems", MilCIS 2015, doi:10.1109/MilCIS.2015.7348942
- I. Sharafaldin, A.H. Lashkari, and A.A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018, doi:10.5220/0006639801080116

## What reproduces what

| Article | Numbers from | Figure redrawn by `make_figures.py` |
|---|---|---|
| Table 2 (detection performance) | `aggregate.json`, `table_main.tex` (main run) | |
| Table 3 (paired effect sizes), missed-intrusion reduction | `analysis.py` → `paper_statistics.json` | |
| Table 4, Fig. 2 (risk-control validity) | `analysis.py` | `fig2_risk_validity` |
| Fig. 3 (operating curve, δ sweep) | `delta_sweep` in `all_records.json` | `fig3_operating_curve` |
| Table 5, Fig. 4 (per-class coverage, Mondrian) | `analysis.py` | `fig4_mondrian` |
| Fig. 5 (analyst budget), analyst-error sweep | `budget_sweep`, `analyst_error_sensitivity` in `all_records.json` | `fig5_budget` |
| Explanations, latency, AURC, active learning (Sec. 6) | `all_records.json`, `al_*.json` | |
| Table 7 (Stage-1 FNR control) | `fnr_control_main` (notebook step 6) → `triage_fnr/fnr_summary.json` | |
| Table 6, Fig. 6 (Stage-2 sweep) | `stage2_sensitivity.py` (or the notebook's last section, off by default), then `analysis.py` | `fig6_sensitivity` |

The main run also writes its own diagnostic figures (`fig_*.pdf`) to `triage_results/`.

All settings used in the article are the defaults in `CONFIG` (top of `triage_ids.py`): δ = 0.01, γ = 0.10, α = 0.05, analyst budget 2%, six seeds (0–5), at most 400,000 flows per dataset (stratified subsample).

## Reproducing the article's exact numbers

`results_article/` holds the outputs of the run reported in the article: `aggregate.json`, `all_records.json`, the active-learning records, `config.json`, `table_main.tex` and the Stage-2 sweep (`sensitivity_results.json`). Every table and figure can be regenerated from them without retraining anything:

```bash
python analysis.py results_article results_article/sensitivity_results.json
python make_figures.py results_article results_article/sensitivity_results.json
```

**A fresh run gives very close but not bit-identical numbers.** Seeds, splits and settings are fixed, but tree learners and floating-point libraries change between versions. The article run used Python 3.13 with NumPy 2.1 and pandas 2.2 on Google Colab; a fresh run of this notebook on Colab (November 2026: NumPy 2.4.6, pandas 2.2.3) gave:

| Quantity | Article run | Fresh run |
|---|---|---|
| UNSW-NB15 exch.: TRIAGE F1 / FNR / MCC | 0.9596 / 0.0635 / 0.8948 | 0.9596 / 0.0634 / 0.8948 |
| UNSW-NB15 exch.: escalation rate | 16.2% | 16.1% |
| UNSW-NB15 exch.: Stage-1 test risk (δ = 0.01), target met | 0.00816, 6/6 | 0.00791, 6/6 |
| ΔF1 vs entropy cascade / vs Stage 2 on all traffic (wins) | +0.0045 / +0.0039 (6/6) | +0.0045 / +0.0039 (6/6) |
| Missed-intrusion reduction vs Stage 1 alone | 21.6% | 22.0% |
| Marginal coverage; worst class marginal → Mondrian | 0.9484; 0.810 → 0.900 | 0.9485; 0.804 → 0.895 |
| UNSW-NB15 official: TRIAGE F1; test risk, target met | 0.9246; 0.0515, 0/6 | 0.9241; 0.0528, 0/6 |
| UNSW-NB15 official: Backdoor coverage marginal → Mondrian | 0.211 → 0.833 | 0.212 → 0.832 |
| UNSW-NB15 official: worst class under Mondrian | 0.554 | 0.542 |
| CIC-IDS2017: TRIAGE F1; escalation at δ = 0.01 | 0.9859; 0% | 0.9861; 0% |
| CIC-IDS2017 at δ = 5×10⁻⁴: escalation, F1 | 5.13%, 0.9970 | 5.56%, 0.9971 |
| CIC-IDS2017: mean conformal set size | 3.33 (one degenerate seed) | 1.00 (no degenerate seed) |

Every comparison and every qualitative conclusion is unchanged: the guarantee holds in all seeds under the exchangeable split and fails in all seeds under the official partition, TRIAGE wins every paired comparison in 6/6 seeds, and Mondrian calibration repairs the rare classes. The degenerate CIC-IDS2017 conformal calibration discussed in the article occurred in one seed of the article run and did not recur in the fresh run. Each run now records its library versions in `environment.json`.

## Runtime and environment

On a free Colab CPU runtime the full main run takes several hours (6 seeds × 2 datasets, plus the official UNSW-NB15 partition, active learning and SHAP). The Stage-2 sweep adds about 3 hours. Every finished run is checkpointed to `triage_results/`; if a session is interrupted, run it again and it resumes.

The article's results were produced on Google Colab with Python 3.13, NumPy 2.1, pandas 2.2, LightGBM, XGBoost and SHAP (see `requirements.txt`). Small numerical differences can appear with other library versions. Bootstrap intervals computed by `analysis.py` can differ from the article in the third decimal because of the resampling random state.

## Repository contents

| File | Purpose |
|---|---|
| `triage_ids.ipynb` | Self-contained notebook: install, download and verify data, run, package results |
| `triage_ids.py` | The same code as a script (`python triage_ids.py`) |
| `stage2_sensitivity.py` | Optional Stage-2 sensitivity sweep (Table 6, Fig. 6) |
| `analysis.py` | Effect sizes, risk-validity, per-class coverage and ANOVA statistics reported in the article |
| `make_figures.py` | Redraws the article's Figs. 2–6 from the run outputs |
| `results_article/` | Outputs of the run reported in the article |
| `requirements.txt` | Python dependencies |

## License

Code: MIT (see `LICENSE`). The datasets are not redistributed here and remain under their owners' terms.
