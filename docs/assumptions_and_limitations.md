# Assumptions and Limitations

This document distinguishes source-confirmed facts, measured observations, assumptions and unresolved questions. Update measured findings only after running the EDA workflow against the official UCI workbook.

## Source-confirmed facts

- Dataset: UCI Default of Credit Card Clients, dataset 350.
- UCI record reports 30,000 instances, 23 explanatory features and no missing values in its metadata. This metadata claim still requires a local workbook check.
- The study concerns customers' default payments in Taiwan.
- UCI's variable description identifies repayment and billing periods from April through September 2005.
- Original paper: Yeh, I.-C., and Lien, C.-H. (2009), The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients, Expert Systems with Applications.
- UCI dataset citation: Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. DOI: 10.24432/C55S3H.
- UCI dataset page states CC BY 4.0.
- The UCI additional variable information documents -1 and 1 through 9 for repayment statuses, education 1 through 4 and marriage 1 through 3.

## Source-definition ambiguities requiring investigation

- Repayment columns are named PAY_0, PAY_2, PAY_3, PAY_4, PAY_5 and PAY_6. There is no raw PAY_1 column. Any standardised mapping must be explicit and must not alter the source workbook.
- The source's additional variable information does not define repayment codes -2 and 0. Record their observed frequency for every PAY column; do not silently recode them.
- The source defines EDUCATION 1–4, but the specification requires investigation of 0, 5 and 6.
- The source defines MARRIAGE 1–3, but the specification requires investigation of 0.

## Data-quality observations to measure locally

Do not report these as findings until the audit code has measured them:
- Missing values per column.
- Duplicate rows after excluding ID, and rows belonging to duplicate groups.
- Observed categorical values and frequencies.
- Negative BILL_AMT counts and ranges by month.
- Target counts and proportions.
- Actual dtypes, min/max values and distributions.
- Correlations among numerical fields.

UCI metadata currently reports no missing values. The local audit must confirm whether the supplied workbook agrees.

## Project decisions already specified

- Preserve the original raw workbook unchanged.
- Drop ID from predictive features in the later development stage.
- Keep SEX and MARRIAGE outside model features but preserve them separately for subgroup assessment.
- Retain AGE and EDUCATION as model features and conduct the specified ablation.
- Do not silently clip negative bill amounts.
- Do not interpret undocumented codes without evidence.
- No suitable observation timestamp is supplied for an out-of-time test; the eventual validation report must record this limitation.
- The initial acquisition and audit stage does not clean, recode, split or train the data. Those operations belong to the development pipeline.

## Dataset generalisation limitations

The data describes a historical Taiwanese population and periods in 2005. It cannot establish performance or suitability for current customers, other geographies, modern products or any specific financial institution. No conclusion about another institution's customers, products or models can be drawn.

## Development dependencies

The development requirements now include:
- `xlrd` for reading the original legacy XLS workbook.
- `matplotlib` for EDA figures.
- `nbconvert` and `ipykernel` for reproducible notebook execution.

These dependencies are installed by the end-to-end CI workflow. They are not serving/runtime dependencies.


## Separate feature-engineering research under review

Draft PR #68 evaluates two engineered repayment-history summaries in a 23-feature Logistic Regression challenger. Its fixed validation comparison and paired group-bootstrap results are described in the reviewer memorandum, but the PR remains draft and unmerged. These results are not part of the canonical 21-feature model card, inventory, frozen three-candidate artifact or candidate-disposition decision. They do not establish causality, population transportability, calibration, fairness or suitability for lending.

The canonical baseline and the experimental challenger must remain separately versioned. Any decision to adopt the engineered features requires a formal change request, updated data/feature contract, integration, independent revalidation and a new authorized use decision. The existing disposition remains NOT APPROVED FOR REAL LENDING USE.
