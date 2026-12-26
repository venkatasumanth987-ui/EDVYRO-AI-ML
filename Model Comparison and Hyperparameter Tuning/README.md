# Model Comparison and Hyperparameter Tuning

## Project Overview

This machine learning project was developed as part of the EdVyro AI & Machine Learning Internship (portal Task 03). Building on the first churn exploration and baseline project, it compares three supervised learning algorithms on the same fictional PageLeaf subscription dataset.

The main objective is to identify a suitable customer churn classifier through systematic hyperparameter tuning, compare precision and recall using repeatable validation, and export a reusable fitted pipeline for later explainability and deployment.

## Project Objectives

- Compare Logistic Regression, Decision Tree and Random Forest classifiers.
- Use identical data partitions and five stratified training folds.
- Tune hyperparameters with a reproducible grid search.
- Evaluate model quality using precision, recall, F1-score, accuracy and ROC-AUC.
- Select the best model based on training cross-validation F1, not holdout performance.
- Document experiments, validation variability and the selected fitted pipeline.

## Tools & Technologies

| Technology | Purpose |
|---|---|
| Python | Model development and reproducible experiments |
| Pandas | Data manipulation and performance reporting |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing, classifiers, GridSearchCV and model evaluation |
| Matplotlib | Comparison charts, ROC curve and confusion matrix |
| Joblib | Export of the fitted preprocessing and model pipeline |
| Microsoft Excel | Official experiment log with comparative metrics |
| Jupyter Notebook | Interactive analytical workflow with executed outputs |
| GitHub | Documentation and version control |

## Project Methodology

1. **Data Preparation:** Reuse the original 800 fictional customers, with 640 training and 160 holdout rows (stratified seed 42). Remove customer identifiers and fit imputation, one-hot encoding and scaling within each training fold.
2. **Model Development:** Train Logistic Regression, Decision Tree and Random Forest using the same input features and training partitions.
3. **Hyperparameter Tuning:** Evaluate 42 configurations with five-fold stratified cross-validation: six logistic, twelve tree and twenty-four forest settings. Search regularization, class weights, tree depth, leaf size and number of estimators.
4. **Model Comparison:** Record mean and fold standard deviation for all five performance metrics. Rank candidates by mean training CV F1.
5. **Selected Model Evaluation:** Evaluate the chosen Logistic Regression pipeline on the 160 holdout customers at a fixed decision threshold of 0.50.
6. **Model Export:** Save the fitted preprocessing and classifier together, along with metadata, reference values, reports and the official completed experiment workbook.

## Cross-Validation Results

| Tuned Model | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5265 ± 0.0249 | 0.7194 ± 0.0514 | **0.6073 ± 0.0303** | 0.7683 ± 0.0179 |
| Decision Tree | 0.4591 ± 0.0515 | 0.6071 ± 0.1244 | 0.5165 ± 0.0541 | 0.6800 ± 0.0446 |
| Random Forest | 0.5239 ± 0.0411 | 0.6326 ± 0.0580 | 0.5711 ± 0.0343 | 0.7444 ± 0.0219 |

Values are mean ± standard deviation across training folds. Logistic Regression (C=0.1, balanced class weights) achieved the strongest mean CV F1. Fold spreads overlap, so the results do not establish universal superiority.

![Tuned model comparison](outputs/figures/06_model_comparison.png)

## Selected Model Holdout Performance

| Metric | Result |
|---|---:|
| Accuracy | 70.63% |
| Precision | 51.52% |
| Recall | 69.39% |
| F1-score | 0.5913 |
| ROC-AUC | 0.7865 |

The tuned model detects 34 of 49 holdout churners and flags 32 stayers incorrectly. Relative to the untuned baseline, recall rises from 51.02% to 69.39%, while precision and accuracy fall. This is a trade-off, not an improvement in every metric.

![Selected model ROC curve](outputs/figures/07_roc_curves.png)

## Key Features & Business Applications

- Automated multi-model training, grid search and validation.
- Detailed experiment logging and comparable metrics with fold variability.
- Selection by a retention-relevant classification metric.
- Reusable serialized preprocessing and model pipeline.
- Potential applications: comparing retention models, prioritizing human-reviewed outreach, understanding precision–recall trade-offs and supporting further validation.

## Project Structure

| File / Folder | Description |
|---|---|
| [Executed notebook](notebooks/03_model_comparison_tuning.ipynb) | Complete training, tuning and analytical workflow |
| `run.py` | Reproduces grid search, metrics, figures and fitted pipeline |
| `src/` | Reusable pipeline and model selection logic |
| [Original dataset](data/subscription-churn-sample.csv) | 800 fictional PageLeaf customers |
| [Model comparison](outputs/model_comparison.csv) | Summary CV results for three tuned models |
| [Grid search results](outputs/grid_search_results.csv) | All 42 candidate configurations |
| [Experiment log](outputs/experiment_log_completed.xlsx) | Completed official experiment workbook |
| [Holdout results](outputs/selected_test_metrics.csv) | Evaluation of the selected classifier |
| [Model artifact](artifacts/churn_pipeline.joblib) | Fitted preprocessing and classifier |
| [Visualizations](outputs/figures/) | Comparison, ROC curve and confusion matrix |
| `requirements.txt` | Python dependencies |

## Installation & Execution

From this project folder using Python 3.12:

```bash
python -m pip install -r requirements.txt
python run.py
```

The executed notebook is available under `notebooks/`. Install Jupyter separately for interactive execution. The training script regenerates CSV reports, plots and model artifacts; the completed Excel workbook is supplied as the recorded official experiment template.

## Dataset & Validation

The original EdVyro PageLeaf dataset is fictional and intended for educational use. Data preprocessing is fitted within each training fold, and the selected model is chosen using cross-validation mean F1. The earlier draft inspected holdout metrics for all three families, although selection remained based on CV F1; the holdout is therefore not a fresh independent validation cohort. Predictions are educational estimates, not calibrated guarantees. Validate with larger independent real-world data before deployment. Only load the included model artifact from a trusted source.

## Learning Outcomes

- Comparing linear and tree-based supervised learning models.
- Building leakage-aware machine learning pipelines.
- Performing stratified cross-validation and hyperparameter search.
- Evaluating model selection trade-offs and reporting metric uncertainty.
- Saving reusable model artifacts and recording reproducible experiments.
- Connecting model evaluation to responsible customer retention decisions.

## Conclusion

The project demonstrates how consistent validation and systematic tuning can inform model selection. Logistic Regression provides the strongest mean training CV F1 among the tested configurations, with a higher holdout recall than the untuned baseline. The selected pipeline is the foundation for the next project on explainability and fairness.

---

**Developed by:** Boddapati Venkata Sumanth

**Internship:** AI & Machine Learning — EdVyro

**Domain:** Data Analytics & Machine Learning

**Algorithms:** Logistic Regression, Decision Tree, Random Forest
