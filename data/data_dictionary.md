# Data dictionary

Status: template. Populate observed types, categories, ranges and frequencies from the official raw dataset. Do not infer undocumented code meanings.

| Raw column | Type | Description | Observed values/range | Treatment or notes |
|---|---|---|---|---|
| ID | Identifier | Record identifier | To be measured | Exclude from predictive features |
| LIMIT_BAL | Numeric | Credit limit | To be measured | Retain after quality review |
| SEX | Categorical | Recorded sex code | To be measured | Exclude from features; retain for subgroup assessment |
| EDUCATION | Categorical/ordinal code | Education code | To be measured | Keep as specified; investigate undocumented codes |
| MARRIAGE | Categorical code | Marital-status code | To be measured | Exclude from features; retain for subgroup assessment |
| AGE | Numeric | Age | To be measured | Keep as feature; perform specified ablation |
| PAY_0 | Ordinal code | Most recent repayment status in source naming | To be measured | Document mapping if standardised to PAY_1 |
| PAY_2 to PAY_6 | Ordinal codes | Earlier repayment status codes | To be measured | Verify source definitions |
| BILL_AMT1 to BILL_AMT6 | Numeric | Bill statement amounts | To be measured | Investigate negative values; do not clip silently |
| PAY_AMT1 to PAY_AMT6 | Numeric | Previous payment amounts | To be measured | Review ranges and distributions |
| default payment next month | Binary target | Whether client defaulted next month | To be measured | Target; never use as a feature |

Investigate PAY codes -2, -1 and 0, EDUCATION codes 0, 5 and 6, and MARRIAGE code 0. Record observed frequencies. Do not assign unsupported meanings.
