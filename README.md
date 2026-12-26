# EDVYRO-AI-Machine-Learning

AI & Machine Learning Internship portfolio by **Boddapati Venkata Sumanth**. This repository brings together a complete customer churn analysis workflow using the original fictional PageLeaf subscription dataset.

## Internship Projects

| Task | Project | Status |
|---|---|---|
| 02 | [Churn Data Exploration and Baseline Model](Churn%20Data%20Exploration%20and%20Baseline%20Model/) | Completed and uploaded |
| 03 | [Model Comparison and Hyperparameter Tuning](Model%20Comparison%20and%20Hyperparameter%20Tuning/) | Completed and uploaded |
| 04 | [Model Explainability and Fairness](Model%20Explainability%20and%20Fairness/) | Completed and uploaded |
| 05 | Deployment and Prediction | Prepared; upload pending |
| Dashboard | ChurnIQ unified dashboard | Vercel deployment pending |

## Project Overview

The first project establishes a baseline using exploratory analysis, stratified train/test splitting, leakage-aware preprocessing and logistic regression. It uses 800 supplied fictional customer records (245 observed churners). The baseline logistic model obtains 75.63% accuracy, 51.02% recall and 0.7825 ROC-AUC on held-out data; accuracy alone is insufficient for retention decisions. The detailed project README explains the complete methodology, results, business applications and execution steps.

The second project compares three classifiers across 42 configurations with five-fold stratified cross-validation. Tuned Logistic Regression was selected by mean training CV F1 (0.6073 ± 0.0303); its holdout recall is 69.39% and ROC-AUC is 0.7865. The completed experiment log and fitted pipeline are included. The reused holdout is not a new independent validation cohort.

The third project audits the fitted model using global permutation importance, individual low/borderline/high score explanations, and region- and plan-level recall and false-positive rates. App rating is the top global signal; group disparities and small sample sizes motivate further independent validation. The completed official fairness workbook is included.

## Technologies

Python • Pandas • NumPy • Scikit-learn • Matplotlib • Jupyter Notebook • GitHub

## Project Links

- [First project: complete documentation](Churn%20Data%20Exploration%20and%20Baseline%20Model/README.md)
- [Executed notebook](Churn%20Data%20Exploration%20and%20Baseline%20Model/notebooks/02_data_exploration_baseline.ipynb)
- [Model evaluation](Churn%20Data%20Exploration%20and%20Baseline%20Model/outputs/baseline_metrics.csv)
- [Second project: complete documentation](Model%20Comparison%20and%20Hyperparameter%20Tuning/README.md)
- [Model tuning notebook](Model%20Comparison%20and%20Hyperparameter%20Tuning/notebooks/03_model_comparison_tuning.ipynb)
- [Completed experiment log](Model%20Comparison%20and%20Hyperparameter%20Tuning/outputs/experiment_log_completed.xlsx)
- [Third project: complete documentation](Model%20Explainability%20and%20Fairness/README.md)
- [Explainability and fairness notebook](Model%20Explainability%20and%20Fairness/notebooks/04_explainability_fairness.ipynb)
- [Completed fairness workbook](Model%20Explainability%20and%20Fairness/outputs/fairness_check_completed.xlsx)

---

**Developed by:** Boddapati Venkata Sumanth  
**Internship:** AI & Machine Learning — EdVyro  
**Dataset:** Fictional PageLeaf subscription data provided for internship learning.
