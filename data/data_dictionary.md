# Data dictionary — UCI Default of Credit Card Clients

> **MR-11 provenance notice:** Any historical source-level target aggregates retained in this dictionary are pre-remediation observations, not part of the current distributable evidence set. Do not use them to infer final-test outcomes or combine them with train/validation summaries. The current EDA exporter withholds whole-source target distributions and outcome-derived summaries; see [the MR-11 export contract](../docs/TEST_BOUNDARY_EXPORT_CONTRACT.md). Historical observations are retained rather than silently rewritten.


Status: source-based definitions are recorded below. Actual observed dtypes, category frequencies, ranges and counts are to be generated from the downloaded original workbook and saved by the EDA workflow. Do not interpret undocumented codes without evidence.

Dataset source: UCI Machine Learning Repository, dataset 350. The original record reports 30,000 instances and 23 explanatory features. The target is an additional response column. UCI source description covers repayment and billing information from April through September 2005.

| Raw column | Source role | Data type / measurement | Official source description | Documented codes / units | Known ambiguity or treatment |
|---|---|---|---|---|---|
| ID | Identifier | Integer identifier | Client record identifier | Identifier | Never use as a predictive feature |
| LIMIT_BAL | Feature X1 | Integer, monetary | Amount of given credit, including individual and supplementary family credit | NT dollars | Inspect observed range and distribution |
| SEX | Feature X2 | Categorical code | Gender | 1 = male; 2 = female | Retain separately for subgroup analysis; exclude from model features per project specification |
| EDUCATION | Feature X3 | Categorical code | Education level | 1 = graduate school; 2 = university; 3 = high school; 4 = others | Values 0, 5 and 6 require observed-frequency checks; source does not define them in its additional variable information |
| MARRIAGE | Feature X4 | Categorical code | Marital status | 1 = married; 2 = single; 3 = others | Value 0 requires investigation; retain separately for subgroup analysis and exclude from model features |
| AGE | Feature X5 | Integer, years | Age in years | Years | Keep as a feature; later perform specified with/without ablation |
| PAY_0 | Feature X6 | Ordinal repayment-status code | Repayment status in September 2005 | Source describes -1 = pay duly; 1–8 = delays of 1–8 months; 9 = 9 months and above | Original name is PAY_0, not PAY_1. Values -2 and 0 are not defined in the UCI additional variable information |
| PAY_2 | Feature X7 | Ordinal repayment-status code | Repayment status in August 2005 | Same documented scale as PAY_0 | Values -2 and 0 are not defined in the UCI additional variable information |
| PAY_3 | Feature X8 | Ordinal repayment-status code | Repayment status in July 2005 | Same documented scale as PAY_0 | Values -2 and 0 are not defined in the UCI additional variable information |
| PAY_4 | Feature X9 | Ordinal repayment-status code | Repayment status in June 2005 | Same documented scale as PAY_0 | Values -2 and 0 are not defined in the UCI additional variable information |
| PAY_5 | Feature X10 | Ordinal repayment-status code | Repayment status in May 2005 | Same documented scale as PAY_0 | Values -2 and 0 are not defined in the UCI additional variable information |
| PAY_6 | Feature X11 | Ordinal repayment-status code | Repayment status in April 2005 | Same documented scale as PAY_0 | Values -2 and 0 are not defined in the UCI additional variable information |
| BILL_AMT1 | Feature X12 | Integer, monetary | Bill statement amount in September 2005 | NT dollars | Inspect negative values; do not silently clip |
| BILL_AMT2 | Feature X13 | Integer, monetary | Bill statement amount in August 2005 | NT dollars | Inspect negative values; do not silently clip |
| BILL_AMT3 | Feature X14 | Integer, monetary | Bill statement amount in July 2005 | NT dollars | Inspect negative values; do not silently clip |
| BILL_AMT4 | Feature X15 | Integer, monetary | Bill statement amount in June 2005 | NT dollars | Inspect negative values; do not silently clip |
| BILL_AMT5 | Feature X16 | Integer, monetary | Bill statement amount in May 2005 | NT dollars | Inspect negative values; do not silently clip |
| BILL_AMT6 | Feature X17 | Integer, monetary | Bill statement amount in April 2005 | NT dollars | Inspect negative values; do not silently clip |
| PAY_AMT1 | Feature X18 | Integer, monetary | Previous payment amount in September 2005 | NT dollars | Inspect observed range and distribution |
| PAY_AMT2 | Feature X19 | Integer, monetary | Previous payment amount in August 2005 | NT dollars | Inspect observed range and distribution |
| PAY_AMT3 | Feature X20 | Integer, monetary | Previous payment amount in July 2005 | NT dollars | Inspect observed range and distribution |
| PAY_AMT4 | Feature X21 | Integer, monetary | Previous payment amount in June 2005 | NT dollars | Inspect observed range and distribution |
| PAY_AMT5 | Feature X22 | Integer, monetary | Previous payment amount in May 2005 | NT dollars | Inspect observed range and distribution |
| PAY_AMT6 | Feature X23 | Integer, monetary | Previous payment amount in April 2005 | NT dollars | Inspect observed range and distribution |
| default payment next month | Target | Binary response | Whether the client defaulted on payment next month | 1 = yes; 0 = no | Target only; never include as a model input |

## Repayment naming

The UCI source maps X6 to PAY_0 (September 2005), X7 to PAY_2 (August), X8 to PAY_3 (July), X9 to PAY_4 (June), X10 to PAY_5 (May), and X11 to PAY_6 (April). There is no source column named PAY_1. If the development pipeline chooses to standardise the most recent period to PAY_1, it must explicitly map PAY_0 to PAY_1 and preserve a documented mapping back to the source name. Do not rename the raw workbook.

## Code documentation limits

The UCI additional variable information documents -1 and delays 1 through 9 for repayment status. It does not define -2 or 0. Do not assign meanings to those values without a reliable source. The UCI additional information defines education codes 1–4 and marital codes 1–3; it does not define EDUCATION values 0, 5, 6 or MARRIAGE value 0.

## Dataset-level limitations

The source describes a historical Taiwanese credit-card population and repayment/billing periods from April through September 2005. There is no observation date column suitable for an out-of-time validation split in the provided tabular data. This limitation must be stated in the eventual validation report.

## Measured fields to append after acquisition

The EDA workflow will generate actual observed types, non-null counts, unique-value counts, category frequencies, missing-value counts, duplicate counts, numerical ranges, negative bill amounts and target proportions. Do not fill these values manually.


## Measured source audit snapshot — 27 November 2026

Verified from the downloaded official UCI workbook by the automated EDA workflow:

- Observed shape: 30,000 rows and 25 columns (ID, 23 explanatory variables and target).
- Missing values: zero across the 25 columns.
- Target: 23,364 non-default observations (77.88%) and 6,636 default observations (22.12%).
- Duplicate rows after the first, comparing all fields except ID: 35. A total of 70 rows belong to duplicate groups.
- Undocumented education values: EDUCATION=5 (280), EDUCATION=6 (51), EDUCATION=0 (14).
- Undocumented marital value: MARRIAGE=0 (54).
- Repayment code 0 and -2 are present in every PAY column; their per-column frequencies are recorded in `reports/tables/code_frequencies.csv` in the EDA workflow artifact. They remain semantically ambiguous in the UCI additional variable information.
- Negative bill amounts occur in every BILL_AMT column; exact counts, percentages and extrema are recorded in `reports/tables/negative_bill_amounts.csv`.
- No suitable observation-date field exists for an out-of-time split.

These are data-audit observations, not cleaning decisions. The original workbook is preserved unchanged. Duplicate handling and treatment of undocumented codes must be decided and documented in the development pipeline.


## MR-11 notice — historical aggregate outcome metadata

The “Measured source audit snapshot” above is retained as a **historical pre-MR-11 record**. Its whole-source target counts are not a current distributable evidence output and must not be combined with train/validation outcome summaries to infer a final-test count or rate. The current EDA exporter no longer emits whole-source target prevalence, repayment-by-outcome summaries, target-inclusive numeric summaries/correlations, or outcome plots. The split exporter retains only the final-test partition count and opaque membership SHA256. Existing copies of this document, prior reports, generated tables/figures and CI artifacts are not retroactively sanitized; see [the MR-11 export contract](../docs/TEST_BOUNDARY_EXPORT_CONTRACT.md). The untouched-test attestation remains withheld pending a successful exact-head workflow and independent review of regenerated outputs.
