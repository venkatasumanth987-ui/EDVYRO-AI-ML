# ChurnIQ | AI & Machine Learning Portfolio

ChurnIQ brings four projects from my **EdVyro AI & Machine Learning internship** into one dashboard. Explore customer churn, model performance, explainability and interactive predictions using the fictional PageLeaf subscription dataset. Browse the [report library](https://churniq-edvyro.vercel.app/#resources) for notebooks, datasets, experiment logs and audit results.

[![Live Demo](./docs/readme/live-demo.svg)](https://churniq-edvyro.vercel.app/)
[![Data Explorer](./docs/readme/data-explorer.svg)](https://churniq-edvyro.vercel.app/#dataset)
[![Risk Simulator](./docs/readme/risk-simulator.svg)](https://churniq-edvyro.vercel.app/#predict)

[![ChurnIQ overview showing 800 customers, 30.6% observed churn, holdout recall and subscription-plan breakdown](./docs/readme/overview.jpg)](https://churniq-edvyro.vercel.app/)

## The problem

A subscription business needs more than a list of customers who left. It needs to understand which behaviours are associated with churn, find a model that catches at-risk customers, examine the model's errors across groups and explain individual risk scores before suggesting human-reviewed retention action.

## How it works

### 1. Explore the data and compare models

**[Churn Data Exploration and Baseline Model](./Churn%20Data%20Exploration%20and%20Baseline%20Model/)** · Analyze 800 fictional customer records, including 245 churners and 555 retained customers. Apply leakage-aware preprocessing and a stratified 80:20 split. The baseline Logistic Regression model achieved **75.63% accuracy**, 51.02% churn recall and 0.7825 ROC-AUC on the 160-customer holdout. [Explore the data](https://churniq-edvyro.vercel.app/#dataset) or [view the executed notebook](./Churn%20Data%20Exploration%20and%20Baseline%20Model/notebooks/02_data_exploration_baseline.ipynb).

**[Model Comparison and Tuning](./Model%20Comparison%20and%20Tuning/)** · Compare Logistic Regression, Decision Tree and Random Forest across **42 hyperparameter configurations** with five-fold stratified cross-validation. Balanced Logistic Regression was selected by mean CV F1 (0.6073 ± 0.0303). Holdout churn recall increased from 51.02% to 69.39%, while accuracy and precision decreased. The selected model's held-out ROC-AUC was 0.7865. [View the experiment log](./Model%20Comparison%20and%20Tuning/outputs/experiment_log_completed.xlsx).

[![Model comparison dashboard with tuning results, cross-validation metrics and selected model results](./docs/readme/model-comparison.jpg)](https://churniq-edvyro.vercel.app/#models)

### 2. Explain predictions and check group performance

**[Explainability and Fairness Check](./Explainability%20and%20Fairness%20Check/)** · Use permutation importance and three individual prediction examples to understand model behaviour. App rating was the strongest global signal (mean ROC-AUC reduction of 0.0789); observed churn was 42.63% for ratings 1–3 versus 16.99% for ratings 4–5. These are associations, not causal effects.

[![Explainability dashboard with global permutation feature importance and top five model signals](./docs/readme/explainability.jpg)](https://churniq-edvyro.vercel.app/#explain)

Check recall and false-positive rates across four regions and three plans. The maximum recall gaps were 29.52 percentage points across regions and 25.00 across plans. Small group sample sizes mean these are audit signals, not proof of discrimination or fairness. [Review the completed fairness workbook](./Explainability%20and%20Fairness%20Check/outputs/fairness_check_completed.xlsx).

[![Fairness audit comparing recall and false-positive rates for seven groups](./docs/readme/fairness.jpg)](https://churniq-edvyro.vercel.app/#fairness)

### 3. Deploy an interactive prediction demo

**[Deployed Prediction Demo Capstone](./Deployed%20Prediction%20Demo%20Capstone/)** · Package the selected fitted preprocessing and model pipeline, validate customer inputs, and return a churn score, illustrative risk band and the three strongest model reasons. The live simulator uses the exported trained model directly in the browser; its high-score preset returns **95.6%** for a fictional customer. Try the [risk simulator](https://churniq-edvyro.vercel.app/#predict) or inspect the [Streamlit source](./Deployed%20Prediction%20Demo%20Capstone/app.py).

[![Live prediction simulator showing a fictional high-score customer, estimated risk and top model reasons](./docs/readme/risk-simulator.jpg)](https://churniq-edvyro.vercel.app/#predict)

## Languages and tools

| Tool | Role |
| --- | --- |
| Python, pandas and NumPy | Explore records, clean data and prepare features. |
| scikit-learn and Joblib | Train classifiers, tune hyperparameters, evaluate and export fitted pipelines. |
| Matplotlib and Jupyter Notebook | Visualize results and document reproducible experiments. |
| Microsoft Excel | Store the completed model experimentation and fairness audit workbooks. |
| HTML, CSS and JavaScript | Render the responsive dashboard and run exported model inference in the browser. |
| Streamlit, GitHub and Vercel | Provide the Python app, manage version control and host the live portfolio dashboard. |

## Project structure

```text
EDVYRO-AI-ML/
├── Churn Data Exploration and Baseline Model/   Data quality, EDA and baseline
├── Model Comparison and Tuning/                Grid search, evaluation and fitted model
├── Explainability and Fairness Check/          Feature importance and group audit
├── Deployed Prediction Demo Capstone/          Python app, prediction tests and model
├── EdVyro Dashboard/                           Unified ChurnIQ website and deployment config
├── docs/readme/                                Dashboard screenshots and navigation buttons
└── README.md
```

## Run locally

Use Python 3.12 for the analytical projects. To preview the dashboard, clone the repository and start its static server.

```bash
git clone https://github.com/venkatasumanth987-ui/EDVYRO-AI-ML.git
cd EDVYRO-AI-ML
python -m http.server 8000 --directory "EdVyro Dashboard/public"
```

Open [http://localhost:8000](http://localhost:8000). No Node.js build or environment variables are required for the browser dashboard.

To reproduce an analysis, open its task folder in a Python virtual environment and run `python -m pip install -r requirements.txt`, then `python run.py`. To run the capstone, use the following commands from the repository root:

```bash
cd "Deployed Prediction Demo Capstone"
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

## Notes and resources

- [Data Explorer](https://churniq-edvyro.vercel.app/#dataset) includes the 800 supplied fictional records; the [report library](https://churniq-edvyro.vercel.app/#resources) provides the executed notebooks, CSVs and Excel workbooks.
- The model uses the same 160-customer holdout throughout the workflow; it is not an independent validation cohort. Scores are educational estimates, not calibrated probabilities or guarantees. Verify performance and group errors on larger independent real-world data before using the model for decisions.
- The Vercel dashboard is live and its risk simulator was verified. The separate Streamlit implementation is included, but its full UI validation and deployment on an internship-listed hosting platform (Streamlit Community Cloud, Hugging Face Spaces or Render) remain pending. See the [deployment guide](./Deployed%20Prediction%20Demo%20Capstone/docs/DEPLOYMENT.md).

## About the author

**[B Venkata Sumanth](https://github.com/venkatasumanth987-ui)**

I work on data analytics, machine learning and web applications. I enjoy turning practical questions into projects that others can run, explore and learn from.
