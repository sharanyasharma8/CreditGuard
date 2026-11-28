# UCI dataset audit

## Source and reproducibility

CreditGuard uses the UCI Machine Learning Repository's [Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients), which describes credit-card customers in Taiwan and repayment information from 2005. The original workbook is downloaded without editing; archive and workbook checksums are recorded in `data/raw/dataset_manifest.json`.

The initial acquisition and EDA workflow completed in [GitHub Actions run 46032285854](https://github.com/sharanyasharma8/CreditGuard/actions/runs/46032285854).

Verified commands in that run:

- `ruff check .`
- `pytest -q` — 12 tests passed
- `python scripts/download_data.py`
- `python scripts/run_eda.py`
- Execute `notebooks/01_eda.ipynb` with `nbconvert`

The workflow generated 10 CSV audit tables and 16 figures. The raw workbook remains outside Git.

## Measured snapshot

| Check | Result |
|---|---:|
| Rows | 30,000 |
| Columns, including ID and target | 25 |
| Missing values | 0 |
| Target 0 | 23,364 (77.88%) |
| Target 1 | 6,636 (22.12%) |
| Duplicate rows after the first, excluding ID | 35 |
| Rows belonging to duplicate groups, excluding ID | 70 |
| Invalid target values | 0 |

### Values outside the documented category ranges

| Field | Value | Count |
|---|---:|---:|
| EDUCATION | 0 | 14 |
| EDUCATION | 5 | 280 |
| EDUCATION | 6 | 51 |
| MARRIAGE | 0 | 54 |

Repayment values `-2` and `0` occur in every PAY column. The UCI variable description does not define those values. Their meaning should not be inferred without supporting evidence.

### Negative bill amounts

| Field | Negative rows |
|---|---:|
| BILL_AMT1 | 590 |
| BILL_AMT2 | 669 |
| BILL_AMT3 | 655 |
| BILL_AMT4 | 675 |
| BILL_AMT5 | 655 |
| BILL_AMT6 | 688 |

Negative values are preserved in the original data.

## Decisions still required before modelling

1. **Duplicate groups:** prevent equivalent feature/target rows from crossing split boundaries. The split policy should retain group membership or document a justified deduplication rule.
2. **Undocumented codes:** document and test the treatment of EDUCATION values 0, 5 and 6; MARRIAGE value 0; and PAY values -2 and 0.
3. **Sensitive attributes:** keep SEX and MARRIAGE out of the predictive feature matrix while preserving aligned values for separately governed subgroup assessment.
4. **Source naming:** the original repayment columns are PAY_0 and PAY_2 through PAY_6. Any mapped naming convention must retain this source mapping.
5. **Time split:** the source does not provide a suitable observation timestamp for an out-of-time test.

The audit describes the source data; it does not clean, recode, split or train the data.
