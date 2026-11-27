# Dataset source and handling

Planned source: Default of Credit Card Clients, UCI Machine Learning Repository.

- Official record: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- Original study: Yeh, I.-C. and Lien, C.-H. (2009), "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", Expert Systems with Applications, 36(2), 2473–2480.
- Context: Taiwanese credit-card clients; historical observations from 2005.
- Target: default payment next month.

Download from the official source using the future acquisition script. Preserve raw data unchanged under data/raw/. Record an observed SHA256 checksum and download metadata. A local checksum verifies file integrity after acquisition but does not independently prove source authenticity. Do not commit raw or processed data. Verify the current dataset licence and permitted use before redistribution.
