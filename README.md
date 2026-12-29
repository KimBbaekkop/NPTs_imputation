# Beyond Reconstruction Accuracy: How Imputation and Sample Aggregation Shape Scientific Inference

This repository holds the code for the study of the same title. The study benchmarks seven
imputation methods on neuropsychological assessment data:

- a conditional denoising diffusion probabilistic model (DDPM)
- multivariate imputation by chained equations (MICE)
- ReMasker
- MissForest
- k-nearest neighbors (kNN)
- mean imputation
- median imputation

The data come from four datasets: ADNI, NACC-MMSE, NACC-MoCA and OASIS-3. Each dataset is tested
under three missingness mechanisms (MCAR, MAR, MNAR) at three rates (25, 50, 75%). Every setting
has 30 runs: 3 training seeds × 10 fixed test masks.

The methods are compared on three groups of measures:

- **Reconstruction:** MSE, MAE and CRPS.
- **Distributional fidelity:** feature-wise W1, sliced Wasserstein distance, correlation
  preservation error and classifier two-sample test accuracy.
- **Downstream estimates:** diagnostic-group effect sizes (Cohen's d) and the proportion of visits
  below cognitive screening cutoffs.

For DDPM and MICE, two ways of using the five generated draws are compared. Analyze-first computes
the statistic on each completed dataset and then averages it. Average-first averages the draws and
then computes the statistic.

The diagnosis is never an input to any imputation model. It is used only to stratify the
participant-level partition and in the downstream analyses.

## Data

The repository contains no participant-level data, imputed values or trained weights. ADNI
(<https://adni.loni.usc.edu/>), NACC (<https://naccdata.org/>) and OASIS-3
(<https://sites.wustl.edu/oasisbrains/>) data are available to qualified researchers through each
study's data access procedure. The data use agreements do not allow redistribution.

[`datasets/README.md`](datasets/README.md) lists the columns that each `datasets/<dataset>/data.csv`
must contain. `datasets/Info/*.json` gives the positions of the imputation features. Each file
holds one row per visit, and every visit is complete on all features.

## Environment

All reported results were produced with Python 3.12 and the package versions in
[`requirements.txt`](requirements.txt):

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Other versions can give different results. With scikit-learn 1.6.0, for example, the partition
search selects a different split and MissForest returns different imputations.

The experiments ran on a Linux server with four NVIDIA RTX A6000 GPUs (48 GB) and 48 CPU cores.
Training the 108 DDPM models took about six hours with two jobs per GPU.

## Running the pipeline

Run every command from the repository root. Outputs are written under `datasets/`, `saved_models/`,
`experiments/imputed/` and `evaluation_results/`. Git ignores all of them.

```bash
# 1. Participant-disjoint partitions and test masks
python data_prep/split_data.py                # train/val/test = 8:1:1, grouped by participant, stratified by diagnosis
python data_prep/drop_duplicate_visits.py     # NACC-MoCA: removes one duplicated visit from train.csv
python data_prep/generate_mask.py             # 10 masks per dataset x mechanism x rate

# 2. Imputation
bash ddpm/train_ddpm.sh                       # 108 DDPM models: 4 datasets x 9 settings x seeds 42, 43, 44
bash ddpm/test_ddpm.sh                        # DDIM sampling (100 steps), 5 draws per masked entry
python baselines/run_baselines.py             # mean, median, kNN, MissForest and MICE (5 draws)

# 3. Evaluation
bash evaluation/run_all_eval.sh               # pointwise, distribution, cutoff, Cohen's d, histograms, C2ST
python evaluation/eval_youden.py              # training-set Youden cutoffs
python evaluation/eval_cohen_d_extra.py       # imputed-visit share, Rubin intervals, masked-visit-only d
python evaluation/eval_cohen_d_cluster.py     # participant-level bootstrap variance for Cohen's d intervals
bash evaluation/run_c2st_perm.sh              # participant-level C2ST permutation test (B = 199)
python evaluation/eval_paired_diff.py         # crossed seed x mask bootstrap of paired method differences
python evaluation/summarize_cohen_d_extra.py  # summaries of the supplementary Cohen's d analyses
```

- `run_pipeline.sh` chains steps 2 and 3. It waits for training and the baselines, runs DDPM
  inference, checks that every setting is complete, and then calls `evaluation/run_all_eval.sh`.
- GPU use is set with environment variables: `GPUS` and `JOBS_PER_GPU`, or `DEVICE` and `JOBS`
  for `evaluation/run_c2st_perm.sh`.

ReMasker has its own setup step because its original code is not redistributed here; see
[`remasker/README.md`](remasker/README.md):

```bash
pip install timm
bash remasker/setup_remasker.sh               # clones the original ReMasker code and applies the study's patches
python remasker/run_remasker.py               # 108 ReMasker models and their test-mask imputations
```

It writes the imputations in the layout the evaluation reads:
`experiments/imputed/seed<S>/<dataset>/remasker/rate<R>/<MCAR|MAR|MNAR>/test_imputed_<i>.csv`.

## Where each result comes from

The tables and figures in the article were assembled from the result files listed here. Paths are
under `evaluation_results/` unless stated otherwise. Primary results use `rounding == "raw"` and,
for DDPM and MICE, `mode == "draw_avg"` (analyze-first).

| Article | Scripts | Result files |
|---|---|---|
| Table 1 | `split_data.py` | `datasets/<dataset>/{train,val,test}.csv`, `datasets/<dataset>/split_config.json` |
| Table 3 | `eval_pointwise.py`, `eval_distribution.py`, `eval_c2st.py` | `pointwise/pointwise_summary.csv`, `distribution/distribution_summary.csv`, `c2st/c2st_summary.csv` (ranks of the 30-run means) |
| Figure 1 | `eval_pointwise.py` | `pointwise/pointwise_summary.csv` |
| Figure 2 | `eval_histograms.py` | `histograms/hist_counts.csv.gz` |
| Figure 3 | `eval_cohen_d.py`, `eval_cutoff.py` | `cohen_d/cohen_d_summary.csv`, `cutoff/cutoff_summary.csv` |
| Figure 4 | `eval_cohen_d.py` | `cohen_d/cohen_d_summary.csv` |
| Figure S1 | `eval_distribution.py`, `eval_c2st.py` | `distribution/distribution_summary.csv`, `c2st/c2st_summary.csv` |
| Figure S2 | `eval_cohen_d.py`, `summarize_cohen_d_extra.py` | `cohen_d_extra/item10_group_sd_ratio_floor_features.csv` |
| Figure S3 | `eval_cohen_d_cluster.py` | `cohen_d_cluster/cluster_ci_coverage_equal_weight.csv`, `cohen_d_cluster/cluster_ci_coverage_by_dataset.csv` (rows with `variance == "cluster"`) |
| Table S1 | `eval_common.py` (feature ranges and scoring units) | none |
| Table S2 | `train_ddpm.sh` (per-dataset settings) | none |
| Table S3 | `eval_pointwise.py`, `eval_distribution.py`, `eval_c2st.py`, `eval_paired_diff.py`, `eval_c2st_perm.py`, `eval_cohen_d_cluster.py`, `generate_mask.py` | the `*_summary.csv` files above, `method_comparisons/paired_differences*.csv`, `c2st_perm/c2st_perm_per_draw.csv`, `cohen_d_cluster/`, `datasets/<dataset>/masks/` |
| Table S4 | `eval_cohen_d.py`, `eval_cohen_d_extra.py`, `summarize_cohen_d_extra.py`, `eval_cutoff.py`, `eval_youden.py` | `cohen_d/cohen_d_summary.csv`, `cohen_d_extra/item11_imputed_only_vs_all.csv`, `cohen_d_extra/item12_nacc_imp_vs_mci.csv`, `cutoff/cutoff_summary.csv`, `cutoff_youden/youden_cutoffs.csv`, `cutoff_youden/cutoff_youden_summary.csv` |

## Regenerating the partitions and masks

`split_data.py` runs `StratifiedGroupKFold` (10 folds) for seeds 42 to 141. It keeps the seed and
the validation/test fold pair whose row counts are closest to 8:1:1 and whose diagnosis
proportions are closest to the overall proportions. The choice is recorded in
`datasets/<dataset>/split_config.json`. The partitions used in the study are:

| Dataset | Seed | Validation fold | Test fold | Visits (train / val / test) | Participants (train / val / test) |
|---|---|---|---|---|---|
| ADNI | 72 | 4 | 0 | 4,180 / 523 / 522 | 1,280 / 156 / 162 |
| NACC-MMSE | 89 | 8 | 4 | 43,902 / 5,488 / 5,488 | 16,872 / 2,089 / 2,113 |
| NACC-MoCA | 42 | 5 | 0 | 43,905 / 5,488 / 5,488 | 17,617 / 2,202 / 2,221 |
| OASIS-3 | 133 | 3 | 1 | 1,117 / 140 / 140 | 463 / 58 / 59 |

NACC-MoCA's `data.csv` contained one visit twice. Both copies belong to the same participant, so
both fell in the training split. `drop_duplicate_visits.py` removes the second copy after
partitioning, which leaves the partition unchanged.

`generate_mask.py` seeds mask *i* with 42 + *i*. It produces the same masks for every method and
training seed.

With the versions in `requirements.txt`, running `split_data.py`, `drop_duplicate_visits.py` and
`generate_mask.py` on the study's `data.csv` files reproduces the study's partitions and all 1,080
mask files. The NACC-MMSE, NACC-MoCA and OASIS-3 split files are byte-identical. The ADNI split
files hold identical values; only the number format differs (for example `300.0` for `300`).

## Repository layout

| Folder | Purpose |
|---|---|
| `data_prep/` | participant-disjoint partitions (`split_data.py`, `drop_duplicate_visits.py`) and test masks (`generate_mask.py`) |
| `ddpm/` | conditional DDPM: model, preprocessing, training (`train_ddpm.py`, `train_ddpm.sh`) and imputation (`test_ddpm.py`, `test_ddpm.sh`) |
| `baselines/` | mean, median, kNN, MissForest and MICE (`run_baselines.py`) |
| `remasker/` | patches to the original ReMasker code, training (`train_custom.py`) and imputation (`infer_masked_test.py`, `run_remasker.py`) |
| `evaluation/` | evaluation scripts (`eval_*.py`, `run_all_eval.sh`, `run_c2st_perm.sh`) and `summarize_cohen_d_extra.py` |
| `datasets/` | feature lists and the expected data layout |
| `run_pipeline.sh` | DDPM imputation followed by the full evaluation |

## License

The code is released under the MIT License ([`LICENSE`](LICENSE)). Parts of `ddpm/dataset.py`,
`ddpm/model.py` and `ddpm/utils.py` are adapted from Harpoon and DiffPuter, both under the MIT License; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
The original ReMasker code has no license file and is not included; `remasker/setup_remasker.sh`
downloads it from its authors' repository.

## Citation

Citation details will be added on publication.
