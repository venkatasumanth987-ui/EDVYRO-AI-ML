# Churn Data Exploration and Baseline Model

## Project Overview

This machine learning project was developed for the EdVyro AI & Machine Learning Internship. The first technical project (portal Task 02) focuses on analyzing subscription customer behaviour and building a baseline model to predict churn using the fictional PageLeaf customer dataset.

The primary objective is to understand drivers associated with customer cancellation, establish a transparent baseline and evaluate whether a supervised model can identify customers who may need retention support.

## Project Objectives

- Explore customer engagement, subscription tenure, reading behaviour and app ratings.
- Identify missing values, duplicate records and class imbalance.
- Prepare data using leakage-safe preprocessing and a reproducible stratified split.
- Compare an always-stay baseline with logistic regression.
- Evaluate models using accuracy, precision, recall, F1-score, ROC-AUC and confusion matrices.
- Communicate customer retention insights through clear visualizations.

## Tools & Technologies

| Technology | Purpose |
|---|---|
| Python | Reproducible analytics and machine learning |
| Pandas | Data understanding, cleaning and manipulation |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing pipelines, logistic regression and model evaluation |
| Matplotlib | Exploratory visualizations and confusion matrices |
| Jupyter Notebook | Interactive analytical workflow and executed outputs |
| GitHub | Project documentation and version control |

## Project Methodology

1. **Data Understanding:** Examine 800 customer records, 13 columns and the target distribution: 245 churned customers and 555 retained customers.
2. **Data Preprocessing:** Identify missing session durations and app ratings. Exclude customer identifiers, split 80:20 with stratification (seed 42), and fit median imputation, one-hot encoding and scaling using training data only.
3. **Exploratory Analysis:** Compare login recency, tenure, books read, subscription plan and engagement between churned and retained customers.
4. **Baseline Development:** Compare an always-not-churned classifier against untuned logistic regression.
5. **Evaluation:** Assess both models on the same held-out 160 customers; precision and recall refer to the churn class.
6. **Visualization:** Export charts, analytical summaries and confusion matrices for interpretation.

## Model Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Always not churned | 69.38% | 0.00% | 0.00% | 0.0000 | 0.5000 |
| Logistic Regression | 75.63% | 62.50% | 51.02% | 0.5618 | 0.7825 |

Logistic regression identifies 25 of the 49 holdout churners, while the naive model identifies none. It misses 24 churners and incorrectly flags 15 retained customers. Accuracy alone is insufficient for churn evaluation.

![Baseline confusion matrices](outputs/figures/05_baseline_confusion.png)

## Key Features & Business Applications

- Automated data inspection and reproducible preprocessing.
- Customer engagement analysis and supervised baseline classification.
- Evaluation metrics, exportable reports and data visualizations.
- Potential applications: human-reviewed customer support, engagement campaigns, voluntary retention outreach and identifying gaps in service satisfaction.

## Project Structure

| File / Folder | Description |
|---|---|
| [Executed notebook](notebooks/02_data_exploration_baseline.ipynb) | Data exploration, methodology, model evaluation and charts |
| `run.py` | Reproduces the analytics and baseline evaluation |
| `src/` | Reusable training and preprocessing logic |
| [Original dataset](data/subscription-churn-sample.csv) | 800 fictional customer records |
| [Data dictionary](data/data_dictionary.md) | Column descriptions |
| [Baseline results](outputs/baseline_metrics.csv) | Complete evaluation metrics and confusion counts |
| [Dataset summary](outputs/dataset_summary.json) | Dataset and split information |
| [Missing values](outputs/missing_values.csv) | Data quality report |
| [Visualizations](outputs/figures/) | Five analytical charts |
| `requirements.txt` | Required Python dependencies |

## Installation & Execution

From this project folder, use Python 3.12:

```bash
python -m pip install -r requirements.txt
python run.py
```

The executed Jupyter notebook is also available in `notebooks/`. Install Jupyter separately if interactive execution is needed.

## Dataset & Validation

The original EdVyro PageLeaf dataset is fictional and provided for educational use. The baseline pipeline has been executed on the supplied dataset with a fixed train/test split. The outputs are included. Findings describe associations, not causality, and should not be extrapolated to actual customers without independent validation.

## Learning Outcomes

- Exploratory data analysis and data quality assessment.
- Handling missing data, categorical variables and class imbalance.
- Building a leakage-aware preprocessing and classification pipeline.
- Understanding precision, recall, F1, ROC-AUC and confusion matrices.
- Translating model evaluation into practical retention insights.

## Conclusion

This project demonstrates a reproducible foundation for customer churn analytics. Logistic regression offers an informative improvement over an always-stay classifier; further tuning, explainability and deployment will build on this baseline.

---

**Developed by:** Boddapati Venkata Sumanth

**Internship:** AI & Machine Learning — EdVyro

**Domain:** Data Analytics & Machine Learning

**Algorithm:** Logistic Regression and Dummy Classifier
