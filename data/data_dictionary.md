# Data dictionary — UCI Default of Credit Card Clients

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
