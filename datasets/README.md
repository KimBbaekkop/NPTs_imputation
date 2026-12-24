# Datasets

No participant-level data are distributed with this repository. ADNI, NACC and OASIS-3 data
are available to qualified researchers through each study's own access procedure and data use
agreement, and those agreements do not allow redistribution.

The only files kept here are `Info/<dataset>.json`. Each one gives the positions of the
imputation features in that dataset's `data.csv` (`num_col_idx`, counted from 0) and the number
of features (`target_col_idx`). The diagnosis and identifier columns are never imputation inputs.
The diagnosis is used only to stratify the partition and in the downstream analyses.

## Expected layout

```
datasets/
  Info/<dataset>.json               feature positions (included)
  <dataset>/data.csv                one row per visit, complete on every feature (not included)
  <dataset>/train.csv, val.csv, test.csv, split_*.{json,csv}   written by split_data.py
  <dataset>/masks/rate<R>/<MCAR|MAR|MNAR>/{train,val,test}_mask_<i>.npy   written by generate_mask.py
```

`<dataset>` is one of `adni`, `naccmmse`, `naccmoca` and `oasis`. Each `data.csv` must contain the
columns below, in this order, because the Info files refer to features by position.

### ADNI (`adni`): 5,225 visits, 16 features

Participant column `RID`; diagnosis column `DX` (CN, MCI and dementia, the last coded `AD` in the
prepared file).

All columns: RID, PTID, VISCODE, VISCODE2, VISDATE, PHASE, DX, MMSCORE, CLOCKSCOR, COPYSCOR,
LIMMTOTAL, AVTOT1, AVERR1, AVTOT2, AVERR2, AVTOT3, AVERR3, AVTOT4, AVERR4, AVTOT5, AVERR5, AVTOT6,
AVERR6, AVTOTB, AVERRB, CATANIMSC, CATANPERS, CATANINTR, TRAASCOR, TRAAERRCOM, TRAAERROM, TRABSCOR,
TRABERRCOM, TRABERROM, LDELTOTAL, AVDEL30MIN, AVDELERR1, AVDELTOT, AVDELERR2, FAQFINAN, FAQFORM,
FAQSHOP, FAQGAME, FAQBEVG, FAQMEAL, FAQEVENT, FAQTV, FAQREM, FAQTRAVL, FAQTOTAL, TRAILS, CUBE,
CLOCKCON, CLOCKNO, CLOCKHAN, LION, RHINO, CAMEL, IMMT1W1, IMMT1W2, IMMT1W3, IMMT1W4, IMMT1W5,
IMMT2W1, IMMT2W2, IMMT2W3, IMMT2W4, IMMT2W5, DIGFOR, DIGBACK, LETTERS, SERIAL1, SERIAL2, SERIAL3,
SERIAL4, SERIAL5, REPEAT1, REPEAT2, FFLUENCY, ABSTRAN, ABSMEAS, DELW1, DELW2, DELW3, DELW4, DELW5,
DATE, MONTH, YEAR, DAY, PLACE, CITY, MOCA, CDMEMORY, CDORIENT, CDJUDGE, CDCOMMUN, CDHOME, CDCARE,
CDGLOBAL, CDRSB, TOTSCORE, TOTAL13, ADASQ4SCORE, ADASQ13SCORE

Features: MMSCORE, LIMMTOTAL, AVTOT1, AVTOT2, AVTOT3, AVTOT4, AVTOT5, TRABSCOR, LDELTOTAL,
AVDEL30MIN, FAQTOTAL, MOCA, CDRSB, TOTSCORE, ADASQ4SCORE, ADASQ13SCORE

### NACC-MMSE (`naccmmse`): 54,878 visits, 15 features

Participant column `NACCID`; diagnosis column `NACCUDSD`.

All columns: NACCADC, NACCID, FORMVER, VISITDATE, NACCVNUM, NACCAGE, NACCSEX, CDRSUM, FAQ, NACCMMSE,
LOGIMEM, MEMUNITS, DIGIF, DIGIFLEN, DIGIB, DIGIBLEN, ANIMALS, VEG, TRAILA, TRAILB, WAIS, BOSTON,
NACCUDSD

Features: CDRSUM, FAQ, NACCMMSE, LOGIMEM, MEMUNITS, DIGIF, DIGIFLEN, DIGIB, DIGIBLEN, ANIMALS, VEG,
TRAILA, TRAILB, WAIS, BOSTON

### NACC-MoCA (`naccmoca`): 54,881 visits, 17 features

Participant column `NACCID`; diagnosis column `NACCUDSD`.

All columns: NACCADC, NACCID, FORMVER, VISITDATE, NACCVNUM, NACCAGE, NACCSEX, CDRSUM, FAQ, UDSBENTC,
UDSBENTD, ANIMALS, VEG, TRAILA, TRAILB, UDSVERTN, MOCATOTS, CRAFTVRS, DIGFORCT, DIGFORSL, DIGBACCT,
DIGBACLS, CRAFTDVR, MINTTOTW, NACCUDSD

Features: CDRSUM, FAQ, UDSBENTC, UDSBENTD, ANIMALS, VEG, TRAILA, TRAILB, UDSVERTN, MOCATOTS,
CRAFTVRS, DIGFORCT, DIGFORSL, DIGBACCT, DIGBACLS, CRAFTDVR, MINTTOTW

The `data.csv` used for the partition had 54,882 rows: one visit appeared twice. Both copies
belong to one participant, so both fell in the training split. One copy was then removed from
`train.csv` (43,906 → 43,905 rows), after partitioning and before mask generation; see
`drop_duplicate_visits.py`.

### OASIS-3 (`oasis`): 1,397 visits, 22 features

Participant column `OASISID`; diagnosis column `DX` (partition) and clinical label `dx1`
(diagnostic groups).

All columns: OASISID, days_to_visit, age at visit, MMSE, CDRSUM, DX, dx1, PSY019, PSY021, ANIMALS,
VEG, mentcont, digsym, tma, tmb, lettnum, simon, udsbentc, udsbentd, udsverfc, udsverlc, craftvrs,
crafturs, craftdvr, craftdre, mocatots, FAQ

Features: MMSE, CDRSUM, PSY019, PSY021, ANIMALS, VEG, mentcont, digsym, tma, tmb, lettnum, simon,
udsbentc, udsbentd, udsverfc, udsverlc, craftvrs, crafturs, craftdvr, craftdre, mocatots, FAQ

## Diagnostic groups

The groups are defined in `eval_cohen_d.py`. The dementia group is all-cause clinical dementia in
every cohort.

- ADNI: CN, MCI and Dementia.
- NACC: `NACCUDSD` 1 = CN, 3 = MCI, 4 = Dementia, and IMP = codes 2 and 3.
- OASIS-3: CN, Dementia (any cause) and ABN (every labelled non-CN visit).
