# ReMasker

ReMasker (Du et al., 2024) imputes with a masked autoencoder. This folder holds the changes made
for this study and the scripts that train the models and impute the test masks.

The original code (<https://github.com/tydusky/remasker>) has no license file, so it is not
copied into this repository. `setup_remasker.sh` clones it into `remasker/upstream/`, which git
ignores, and applies two patches.

| File | Purpose |
|---|---|
| `setup_remasker.sh` | clones the original code at commit `69b4108` and applies the two patches |
| `remasker.patch` | changes used for the reported results (see below) |
| `remasker_imports.patch` | removes unused imports (`hyperimpute`, `tkinter`, `timm.optim`); does not change results |
| `train_custom.py` | trains one model per training mechanism and saves the best-epoch and last-epoch checkpoints |
| `infer_masked_test.py` | imputes the test masks with saved checkpoints |
| `run_remasker.py` | runs both steps for every dataset, mechanism, rate and seed |

## Changes to the original code (`remasker.patch`)

- **Training masks follow the test mechanism.** The original model always hides a random subset
  of the observed values during training (MCAR). `masking_mode` adds MAR and MNAR training masks.
  - MAR: the chance that a value is hidden rises with the mean of the other observed values in
    the same visit.
  - MNAR: the chance rises with the value itself.
  - `masking_strength` (0.5) sets how strongly the values tilt the chance; 0 gives MCAR.
- **Best epoch chosen on a fixed validation mask.** After each epoch the model imputes the cells
  hidden by validation mask 0 of the same setting (`val.csv`). The epoch with the lowest RMSE on
  those cells is kept. The last epoch is saved as well.
- `np.float` is replaced by `np.float64` for NumPy 2.

## Settings

All 108 models (4 datasets × 3 mechanisms × 3 rates × 3 seeds) use the same settings:

| Setting | Value |
|---|---|
| Encoder / decoder depth | 4 / 4 |
| Embedding dimension | 32 |
| Attention heads | 4 |
| MLP ratio | 4 |
| Training mask ratio | the test missing rate (0.25, 0.50 or 0.75) |
| Training mechanism | the test mechanism (MCAR, MAR or MNAR) |
| Masking strength (MAR, MNAR) | 0.5 |
| Epochs | 600, best epoch on validation mask 0 |
| Batch size | 64 |
| Optimizer | AdamW (β = 0.9, 0.95); learning rate 1e-3 × batch size / 64, 40 warm-up epochs, half-cycle cosine decay to 1e-5 |

The values were read from the saved checkpoints of the reported models. The imputation inputs are
the features listed in `datasets/Info/<dataset>.json`. Diagnosis is not an input.

## Running

ReMasker needs `timm` in addition to the packages in `requirements.txt`.

```bash
pip install timm
bash remasker/setup_remasker.sh
python remasker/run_remasker.py                       # all datasets, seeds 42, 43, 44
python remasker/run_remasker.py --datasets adni --seeds 42 --mechanisms MCAR --rates 25
```

- `run_remasker.py` needs the partitions and masks from `data_prep/` (`train.csv`, `val.csv`,
  `test.csv`, `val_mask_0.npy` and `test_mask_<i>.npy`).
- Choose the GPU with `CUDA_VISIBLE_DEVICES`. Settings with existing checkpoints are skipped;
  `--no-skip-existing` retrains them.
- `--impute-only` imputes the test masks with existing checkpoints.

Outputs, all ignored by git:

```
saved_models/remasker/<dataset>/seed<S>/rate<R>/<mode>/{best,last}_<mode>.pt
experiments/imputed/seed<S>/<dataset>/remasker/rate<R>/<MCAR|MAR|MNAR>/test_imputed_<i>.csv
```

The second path is the layout that `evaluation/` reads.
