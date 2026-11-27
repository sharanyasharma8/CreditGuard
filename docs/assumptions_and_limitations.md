# Assumptions and Limitations

Separate measured observations, assumptions and unresolved questions. Do not populate measured findings until the raw dataset is inspected.

## Confirmed from the project specification
1. Dataset: UCI Default of Credit Card Clients, historical Taiwan 2005.
2. No suitable observation timestamp for an out-of-time test.
3. Source repayment naming contains PAY_0 and PAY_2 through PAY_6; any standardised mapping must be explicit.
4. Meanings of repayment codes -2, -1 and 0 require checking against source documentation.
5. EDUCATION codes 0, 5 and 6 and MARRIAGE code 0 require investigation.
6. Negative BILL_AMT values may occur and must not be silently clipped.
7. SEX and MARRIAGE are excluded from model features but retained separately for subgroup analysis.
8. AGE and EDUCATION remain model features and require the specified ablation.

## Observations to measure
- Missing values by column.
- Duplicate records, including after excluding ID.
- Observed categorical values and frequencies.
- Negative and extreme bill/payment amounts.
- Target prevalence overall and by split.
- Correlations and collinearity.
- Feature availability at intended prediction time.

## Limitations
Historical and geographic context limits generalisation. No out-of-time evaluation is available. Subgroup analysis is an educational disparity screen, not a legal fairness determination. No conclusion about American Express customers or models can be drawn.

Verify primary regulatory sources before citing them. Do not imply compliance or regulatory approval.
