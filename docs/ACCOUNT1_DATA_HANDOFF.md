# Account 1 Data Handoff — CreditGuard

Date: 27 November 2026

## Status

Account 1's acquisition and EDA workflow completed successfully in GitHub Actions run [46032285854](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46032285854).

- Ruff: passed.
- Pytest: 12 passed.
- Official UCI XLS acquisition: passed.
- SHA256 recorded in the acquisition manifest.
- Reusable audit command: passed.
- EDA notebook execution with nbconvert: passed.
- Outputs: 10 CSV tables and 16 PNG figures.
- EDA outputs and the dataset manifest were uploaded as the workflow artifact `creditguard-phase1-account1-eda`.

The raw workbook is intentionally not committed. Every local developer must run `python scripts/download_data.py`.

## Verified data snapshot

| Check | Result |
|---|---:|
| Rows | 30,000 |
| Columns including ID and target | 25 |
| Missing values | 0 |
| Target 0 | 23,364 (77.88%) |
| Target 1 | 6,636 (22.12%) |
| Duplicate rows after first, excluding ID | 35 |
| Rows in duplicate groups, excluding ID | 70 |
| Invalid target values | 0 |

### Undocumented values observed

- EDUCATION=5: 280
- EDUCATION=6: 51
- EDUCATION=0: 14
- MARRIAGE=0: 54

Repayment codes 0 and -2 occur in every PAY column. Their frequencies are in the audit tables and the EDA artifact. UCI's additional variable information does not define these codes. Do not silently assign meanings.

### Negative bill values

| Column | Negative rows |
|---|---:|
| BILL_AMT1 | 590 |
| BILL_AMT2 | 669 |
| BILL_AMT3 | 655 |
| BILL_AMT4 | 675 |
| BILL_AMT5 | 655 |
| BILL_AMT6 | 688 |

They are preserved in the raw data.

## Files delivered

- `scripts/download_data.py`: official UCI archive acquisition and checksum manifest.
- `scripts/run_eda.py`: reproducible audit and figure-generation command.
- `src/common/data_audit.py`: workbook loader, measured audit tables and EDA figures.
- `notebooks/01_eda.ipynb`: notebook using reusable package functions.
- `tests/unit/test_data_acquisition.py`: network-free acquisition tests.
- `tests/unit/test_data_audit.py`: synthetic-fixture audit and plotting tests.
- `data/data_dictionary.md`: source-column definitions and measured snapshot.
- `data/README.md`: source, licence, citation and reproducible commands.
- `docs/assumptions_and_limitations.md`: measured findings and unresolved limitations.

## Required next decisions for data preparation

1. **Duplicates:** 35 extra duplicate rows remain in the source. Before a random split, decide whether to deduplicate under an approved policy or keep equivalent rows in the same split group. Do not allow exact feature/target duplicates to leak across splits.
2. **Undocumented codes:** Account 2 must decide how EDUCATION 0/5/6, MARRIAGE 0 and PAY -2/0 are mapped or preserved. Record the rationale and counts before transformation.
3. **Sensitive attributes:** SEX and MARRIAGE stay in a separate aligned dataset for later subgroup assessment, not the predictive feature matrix.
4. **Original columns:** raw repayment columns remain PAY_0, PAY_2, PAY_3, PAY_4, PAY_5 and PAY_6. If PAY_0 is renamed in a working copy, preserve the documented source mapping.
5. **No out-of-time test:** the provided table has no observation timestamp suitable for chronological splitting.

## Reproduction commands

```bash
python -m pip install -r requirements-dev.txt
python scripts/download_data.py
python scripts/run_eda.py
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
pytest -q
ruff check .
```
