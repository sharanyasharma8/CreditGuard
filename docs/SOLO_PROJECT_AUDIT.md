# CreditGuard — Portfolio Presentation and Provenance Standards

**Purpose:** keep the public repository clear, credible, technically specific and suitable for review by a model-risk, data-science or software-engineering hiring manager.

## Project identity

CreditGuard is an individually maintained educational portfolio project using the public UCI Default of Credit Card Clients dataset. Describe the actual project, evidence, technical decisions and limitations. Do not imply a larger team, external institutional reviewer, client engagement or regulatory mandate that does not exist.

The project is not affiliated with, endorsed by or sponsored by American Express. It uses no American Express customer data and is not an American Express model.

## Public-facing language

Use engineering and model-risk responsibilities as the organising structure:

- Data engineering and data quality.
- Model development and artifact management.
- Independent validation and effective challenge.
- Calibration governance and decision policy.
- Serving and operational monitoring.
- Model-risk findings, reporting and integration.

These are project disciplines and code boundaries. They are not separate contributors or claims of institutional independence.

Public READMEs, architecture documents, pull-request descriptions, branch names and comments should not refer to internal task allocation, account numbering, external assistant identities or fictional contributors. Describe work by its technical scope and status.

## Evidence and accuracy

- Distinguish code that is present on the release branch from work that exists only on an open pull request or another branch.
- Identify the workflow, artifact and source revision that support an evidence claim.
- Do not transfer a passing workflow result to a later commit unless it was rerun on that exact revision.
- Distinguish historical calculations from later provenance/integrity refreshes.
- Label synthetic tests, simulations and frozen real-data analysis separately.
- Do not invent metrics, test outcomes, approvals, deployments or review decisions.
- Keep incomplete work visible as in review, blocked or not run rather than presenting it as finished.

## Model-risk discipline

State the dataset's historical and geographic limitations, the unavailable out-of-time assessment, uncertainty and subgroup sample-size limitations, missingness-policy dependency, calibration status, final-test boundary and model-use disposition.

A successful test suite is engineering evidence, not model approval. A validation pass is not a fairness certification, production champion decision, regulatory approval or permission to use a model for lending.

## Authorship and provenance

Do not rewrite commit authorship, timestamps or historical commit messages to make the project appear different from its actual development history. Preserve legitimate workflow provenance where automation produced an artifact or report. Explain automation only where it is relevant to reproducing or interpreting the evidence.

A portfolio description should accurately state the project owner's work and demonstrate personal understanding of the code, methodology, decisions and limitations. Tools may assist development, but no public material should imply external human collaboration or review unless it occurred.

## Review standard

Before publishing a change, ask:

1. Is the claim supported by the code or a specific, inspectable artifact?
2. Does the wording distinguish implementation, integration and approval?
3. Can a reviewer reproduce or trace the stated result?
4. Are assumptions, uncertainty and unresolved risks explicit?
5. Does the document explain why the work matters to model-risk oversight rather than merely listing features?

The public project should tell one coherent story: a carefully scoped credit-model assessment with traceable evidence, effective challenge and an explicit, conservative model-use decision.
