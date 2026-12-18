# Dataset source, licence and handling

## Official UCI source

- Dataset: Default of Credit Card Clients (UCI dataset 350).
- Dataset page: Link: https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients
- UCI download archive: Link: https://archive.ics.uci.edu/static/public/350/default%2Bof%2Bcredit%2Bcard%2Bclients.zip
- UCI metadata: 30,000 instances, 23 explanatory features, classification task, integer/real feature types, and no missing values reported by the repository metadata. These metadata claims must still be checked against the downloaded workbook.
- Context: customers' default payments in Taiwan; the source variable description covers April–September 2005.

## Original paper and required attribution

Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications.

UCI dataset citation:
Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. Link: https://doi.org/10.24432/C55S3H.

## Licence

The current UCI dataset record states Creative Commons Attribution 4.0 International (CC BY 4.0). Reuse and adaptation are permitted with appropriate attribution. Retain the citation and licence reference in derivative work. This statement is based on the UCI dataset page; check the page again if redistribution terms are in question.

## Acquisition and integrity

Run from the repository root:

    python scripts/download_data.py

The script downloads the official UCI ZIP archive, extracts the original XLS workbook without changing its contents, and writes it to data/raw/. It also creates data/raw/dataset_manifest.json containing retrieval time, archive checksum, workbook checksum, source URL and attribution.

UCI does not publish an authoritative SHA256 checksum on the dataset page. The script computes SHA256 values for the downloaded archive and extracted workbook. These hashes support subsequent byte-integrity checks; they do not independently prove source authenticity.

A verified existing workbook is not downloaded again. If a workbook exists without a matching manifest, the script preserves it and exits with an error. Use --force only after deciding that replacement is appropriate.

## Raw-data policy

- Never edit the raw XLS workbook.
- Do not commit raw or processed data to Git.
- Perform cleaning, recoding, splitting and feature engineering only in later, reproducible development stages.
- Keep all source columns, including ID, SEX and MARRIAGE, in the raw source.
- Preserve negative bill amounts unless a later documented and tested decision says otherwise.

## Reading the XLS workbook

Install the development dependencies in a Python 3.11 environment using:

    python -m pip install -r requirements-dev.txt

This includes xlrd for reading the legacy XLS workbook, matplotlib for figures, and nbconvert/ipykernel for reproducible notebook execution.

After downloading the dataset, run:

    python scripts/run_eda.py

To execute the notebook from the repository root:

    jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output /tmp/01_eda.executed.ipynb --ExecutePreprocessor.timeout=300
