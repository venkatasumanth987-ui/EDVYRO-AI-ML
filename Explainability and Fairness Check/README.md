# Explainability and Fairness Check

## Project Overview

This machine learning project was developed as part of the EdVyro AI & Machine Learning Internship (portal Task 04). Building on churn exploration and model comparison, it examines how the selected Logistic Regression model behaves, explains individual customer risk scores and evaluates group-level performance differences using the fictional PageLeaf dataset.

The primary objective is to support transparent and responsible customer retention analysis by identifying influential model features, demonstrating interpretable risk explanations and checking whether error rates vary across subscription plans and regions.

## Project Objectives

- Identify influential features using global permutation importance.
- Explain individual predictions for low, borderline and high risk customers.
- Compare observed engagement patterns with model behaviour.
- Calculate confusion counts, recall and false-positive rates across groups.
- Identify performance disparities and limitations of small sample sizes.
- Document practical, human-reviewed mitigation and follow-up recommendations.

## Tools & Technologies

| Technology | Purpose |
|---|---|
| Python | Explainability analysis and model auditing |
| Pandas | Customer records, group summaries and report generation |
| NumPy | Numerical operations and score comparisons |
| Scikit-learn | Permutation importance, model inference and confusion matrices |
| Joblib | Loading the fitted model and preprocessing pipeline |
| Matplotlib | Feature importance, local explanation and fairness charts |
| Microsoft Excel | Official fairness check workbook |
| Jupyter Notebook | Reproducible explanation and audit workflow |
| GitHub | Project documentation and version control |

## Project Methodology

1. **Model Selection:** Reuse the previously selected balanced Logistic Regression pipeline (C=0.1) without training a new model. Maintain the original stratified 640/160 split.
2. **Global Explainability:** Apply permutation importance to held-out features using ROC-AUC with 20 repeats and a fixed random seed. Report mean score decrease and standard deviation.
3. **Behavioural Context:** Compare observed churn rates for key engagement attributes, including app ratings, books read, autopay, tenure and login recency.
4. **Local Explainability:** Select low, near-threshold and high score examples. Replace one feature at a time with its training reference value to calculate probability-score differences and rank the strongest reasons.
5. **Fairness Evaluation:** At the fixed 0.50 decision threshold, calculate confusion counts, recall and false-positive rates for four regions and three subscription plans.
6. **Responsible Interpretation:** Review gaps and group sizes, document limitations, and propose human-reviewed support and independent validation rather than automated decisions.

## Global Feature Importance

| Feature | Mean ROC-AUC decrease | Permutation SD |
|---|---:|---:|
| App rating | 0.0789 | 0.0246 |
| Books read (30 days) | 0.0394 | 0.0156 |
| Autopay | 0.0323 | 0.0179 |
| Subscription tenure | 0.0171 | 0.0098 |
| Days since last login | 0.0137 | 0.0151 |

App rating is the strongest permutation importance signal in this evaluation. Among observed ratings, the fictional churn rate is 42.63% for ratings 1–3 versus 16.99% for ratings 4–5. These descriptive patterns do not establish causation.

![Global feature importance](outputs/figures/09_feature_importance.png)

## Individual Prediction Explanations

| Example | Fictional customer | Risk score | Suggested human-reviewed action |
|---|---|---:|---|
| Low | PL0385 | 3.97% | Continue normal service and offer reading recommendations |
| Borderline | PL0158 | 49.93% | Offer a voluntary satisfaction and engagement check-in |
| High | PL0492 | 95.60% | Prioritize a support review and ask about service issues |

The score changes explain model behaviour relative to a one-feature reference replacement, not additive contributions or causal effects. Balanced logistic scores are not guaranteed calibrated probabilities.

![Local explanations](outputs/figures/10_local_explanations.png)

## Fairness Evaluation

| Group | Holdout size | Actual churners | Recall | False-positive rate |
|---|---:|---:|---:|---:|
| East | 46 | 15 | 60.00% | 19.35% |
| North | 37 | 15 | 86.67% | 27.27% |
| South | 36 | 5 | 80.00% | 41.94% |
| West | 41 | 14 | 57.14% | 25.93% |
| Basic | 72 | 31 | 70.97% | 34.15% |
| Premium | 37 | 6 | 50.00% | 12.90% |
| Standard | 51 | 12 | 75.00% | 35.90% |

Recall gaps are 29.52 percentage points across regions and 25.00 across plans. South has only five actual churners and Premium has six, so estimates are uncertain. Group differences are audit signals, not proof of discrimination or evidence that the system is fair.

![Group fairness evaluation](outputs/figures/11_fairness.png)

## Key Features & Business Applications

- Global feature ranking and customer-level score explanations.
- Group confusion counts, recall, false-positive rates and completed fairness workbook.
- Responsible human-reviewed customer support, voluntary engagement outreach, service-quality evaluation and model audit documentation.
- Follow-up proposal: compare a region-excluded model with the original on a larger independent cohort, auditing both group errors and overall predictive performance.

## Project Structure

| File / Folder | Description |
|---|---|
| [Executed notebook](notebooks/04_explainability_fairness.ipynb) | Complete explanation and group-audit workflow |
| `run.py` | Reproduces model explanations, tables and figures |
| `src/` | Reusable explanation and fairness logic |
| [Original dataset](data/subscription-churn-sample.csv) | 800 fictional PageLeaf customers |
| [Selected fitted model](artifacts/churn_pipeline.joblib) | Previously selected preprocessing and classifier |
| [Feature importance](outputs/feature_importance.csv) | Global model reliance and variability |
| [Customer explanations](outputs/customer_explanations.json) | Three cases with feature effects and suggested actions |
| [Group fairness results](outputs/fairness_by_group.csv) | Error rates and confusion counts |
| [Completed fairness check](outputs/fairness_check_completed.xlsx) | Official workbook with formulas |
| [Visualizations](outputs/figures/) | Global, local and group analysis charts |
| `requirements.txt` | Required Python dependencies |

## Installation & Execution

From this project folder using Python 3.12:

```bash
python -m pip install -r requirements.txt
python run.py
```

The executed notebook is provided in `notebooks/`. Install Jupyter separately for interactive use. The script loads the existing trusted pipeline and regenerates analytical reports and figures; the completed workbook is supplied as the official recorded audit template.

## Dataset & Validation

The original EdVyro PageLeaf dataset is fictional and intended for educational use. The audit uses the same 160 holdout customers as the previous project, rather than a new independent validation cohort. Permutation importance is sensitive to feature correlation; local score differences are not causal. Small group sizes and unknown real-world context limit the conclusions. Use larger independent samples, further fairness analysis and human review before applying any model decisions to actual customers.

## Learning Outcomes

- Interpreting global feature importance and local model predictions.
- Understanding feature-reference explanations and their limitations.
- Calculating group-specific error rates and confusion counts.
- Recognizing sample-size uncertainty and responsibly reporting performance gaps.
- Connecting model transparency and fairness reviews to customer support decisions.

## Conclusion

This project demonstrates how explainability and fairness audits supplement predictive metrics. Global and local explanations provide insight into the model, while group error-rate analysis identifies issues that merit further independent investigation. These results provide a foundation for a transparent educational prediction dashboard.

---

**Developed by:** Boddapati Venkata Sumanth

**Internship:** AI & Machine Learning — EdVyro

**Domain:** Explainable AI, Machine Learning & Responsible Analytics

**Methods:** Permutation Importance, Reference-Replacement Explanations, Group Error-Rate Analysis
