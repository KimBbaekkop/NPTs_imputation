# Manuscript figures and tables

Reconstructs the numerical content of the submission figures from the evaluation exports (not from the original PDF or workbook). Outputs use a comparable Matplotlib layout, not pixel-identical artwork.

## Run

Use an authorized local copy of the evaluation exports, with the original folder structure (`evaluation_results/` and `split_and_mask_summaries/`). Keep both input and output outside the Git checkout.

```sh
python -m pip install -r manuscript_outputs/requirements.txt
python manuscript_outputs/reproduce.py --data /path/to/private/export --out /path/to/private/reproduced
python manuscript_outputs/verify.py --out /path/to/private/reproduced --reference /path/to/private/original/Table_S3.xlsx
```

The verification command compares generated numerical cells with an independently supplied original workbook. The workbook is used only for checking, never to generate results.

## Scope

- Figures 1–4 and S1–S3: PDF plots; Figure 2 pools all-group histogram counts across seeds, using the per-seed denominator exactly once. Out-of-bin annotations use the omitted count fraction. No per-bin CSV is exported.
- Tables 1–3 and S1–S2: CSV. Feature descriptions and hyperparameters are manuscript metadata, not fitted or measured data.
- Table S3: numeric CSV tables and a reconstructed workbook. Per-feature cluster-bootstrap interval counts (S3F) and per-mask diagnostics (S3G) were not in the supplied exports; only available aggregate summaries are output. Rounded missingness-rate summaries are not full-precision per-mask values. Sheet layouts/metadata are not exact copies.
- Table S4: numerical sensitivity summaries and source-level summary tables rather than the originally typeset narrative table.
- Existing evaluation code remains responsible for producing evaluation exports from authorized data. This package does not retrain models.

Never commit evaluation exports, participant-level data, generated data tables, outputs, histogram counts, original workbooks, model weights, or credentials. In particular, the restricted histogram export must remain private. Do not infer permission to redistribute other derived data from the presence of a file in the export. Run locally with authorized data access only.
