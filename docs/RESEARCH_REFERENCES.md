# Selected research references

**Purpose:** a short, selective bibliography for the methods and interpretation used in CreditGuard. These sources provide research context; they do not validate this repository's implementation or results.

1. **Yeh, I.-C. and Lien, C.-H. (2009).** “The Comparisons of Data Mining Techniques for the Predictive Accuracy of Probability of Default of Credit Card Clients.” *Expert Systems with Applications*, 36(2), 2473–2480. [https://doi.org/10.1016/j.eswa.2007.12.020](https://doi.org/10.1016/j.eswa.2007.12.020).  
   *Project connection:* informs the provenance and credit-default probability framing of the UCI source dataset; CreditGuard does not reproduce the paper's Sorting Smoothing Method or its six-method comparison.

2. **Niculescu-Mizil, A. and Caruana, R. (2005).** “Predicting Good Probabilities with Supervised Learning.” *Proceedings of the 22nd International Conference on Machine Learning (ICML 2005)*, 625–632. [https://doi.org/10.1145/1102351.1102430](https://doi.org/10.1145/1102351.1102430).  
   *Project connection:* motivates treating probability calibration as distinct from ranking performance and evaluating probability quality; CreditGuard reports raw probabilities and does not claim that Platt scaling or isotonic calibration has been fitted.

3. **Kozodoi, N., Jacob, J. and Lessmann, S. (2022).** “Fairness in Credit Scoring: Assessment, Implementation and Profit Implications.” *European Journal of Operational Research*, 297(3), 1083–1094. [https://doi.org/10.1016/j.ejor.2021.06.023](https://doi.org/10.1016/j.ejor.2021.06.023).  
   *Project connection:* informs the use of multiple subgroup fairness diagnostics and the caution that fairness criteria and decision objectives can trade off; CreditGuard's subgroup work remains descriptive and does not implement the paper's fairness processors or profit optimisation.

4. **Fuster, A., Goldsmith-Pinkham, P., Ramadorai, T. and Walther, A. (2022).** “Predictably Unequal? The Effects of Machine Learning on Credit Markets.” *The Journal of Finance*, 77(1), 5–47. [https://doi.org/10.1111/jofi.13090](https://doi.org/10.1111/jofi.13090).  
   *Project connection:* motivates scrutiny of how model flexibility can affect group-level credit outcomes; its U.S. mortgage results are contextual research and are not evidence about CreditGuard's historical Taiwan sample.

5. **Rabanser, S., Günnemann, S. and Lipton, Z. (2019).** “Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift.” *Advances in Neural Information Processing Systems 32 (NeurIPS 2019)*. [Paper](https://papers.neurips.cc/paper_files/paper/2019/file/846c260d715e5b854ffad5f70a516c88-Paper.pdf) · [Proceedings page](https://proceedings.neurips.cc/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html).  
   *Project connection:* motivates explicit monitoring for changes in feature and score distributions; CreditGuard implements PSI, KS and Jensen–Shannon diagnostics, not the paper's classifier-based two-sample testing approach.

External papers supply methodological context only. Their findings are not evidence of CreditGuard's own model performance, fairness, calibration, dataset-shift resistance, population suitability or lending readiness.
