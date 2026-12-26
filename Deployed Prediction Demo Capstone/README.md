# Deployed Prediction Demo Capstone

## Project Overview

This capstone project was developed as part of the EdVyro AI & Machine Learning Internship (portal Task 05). It packages the selected fitted Logistic Regression pipeline into an interactive customer churn prediction prototype, using the fictional PageLeaf subscription dataset.

The primary objective is to turn the previous exploratory, model comparison and explainability work into a practical prediction interface. The project provides a Streamlit application for the official deployment route and a unified browser-based ChurnIQ portfolio website with the same exported model.

## Project Objectives

- Load a saved preprocessing and classification pipeline instead of retraining at startup.
- Validate customer details according to the official input rules.
- Estimate customer churn scores and provide interpretable risk bands.
- Display three strongest individual model reasons with reference comparisons.
- Support missing ratings and session durations and reject invalid inputs.
- Offer a responsive unified dashboard and document deployment steps.
- Validate prediction logic, saved model reproducibility and browser inference parity.

## Tools & Technologies

| Technology | Purpose |
|---|---|
| Python | Predictor and input validation |
| Pandas & NumPy | Records, numerical operations and data preparation |
| Scikit-learn | Fitted preprocessing and Logistic Regression classifier |
| Joblib | Model persistence and loading |
| Streamlit | Interactive Python prediction application |
| HTML, CSS, JavaScript | Unified browser dashboard and exported model inference |
| Vercel | Portfolio website hosting |
| Jupyter Notebook | Executed capstone demonstration |
| GitHub | Documentation and version control |

## Project Methodology

1. **Model Packaging:** Reuse the selected Logistic Regression pipeline (C=0.1, balanced class weights) from the previous tasks.
2. **Input Validation:** Enforce official category labels and numeric ranges; derive the monthly fee from the selected plan. Accept explicitly unavailable ratings or duration values.
3. **Prediction:** Compute the estimated churn score, fixed 0.50 predicted class and illustrative low/moderate/high risk band.
4. **Explainability:** Compare each individual feature with its training reference value; show the three strongest score differences, not causal contributions.
5. **Interface:** Provide Streamlit and equivalent browser-based prediction, reports, model information, explainability and fairness views.
6. **Validation:** Test prediction, input errors, missing values, data split and model metrics. Validate exported JavaScript inference against the original Python model.
7. **Hosting:** Publish the Vercel portfolio dashboard from the separate EdVyro Dashboard directory and retain the complete Streamlit application for the approved internship hosting route if needed.

## Selected Model Performance

| Metric | Held-out result |
|---|---:|
| Accuracy | 70.63% |
| Precision | 51.52% |
| Recall | 69.39% |
| F1-score | 0.5913 |
| ROC-AUC | 0.7865 |

The results are based on the same 160 holdout customers used in the preceding project. The model detects 34 of 49 churners. These educational scores are not calibrated guarantees and have not been independently validated in real-world production.

## Key Features & Business Applications

- Validated customer risk calculator, model reasons, risk bands and exportable prediction reports.
- Support for missing values using fitted imputation.
- Reusable fitted model and responsive unified analytics dashboard.
- Human-reviewed customer support and voluntary retention outreach; not automatic service or eligibility decisions.
- Risk bands are illustrative project choices: low below 33%, moderate from 33% to below 65%, high from 65%. The classification threshold is 0.50 separately.

## Project Structure

| File / Folder | Description |
|---|---|
| [Executed notebook](notebooks/05_deployment_capstone.ipynb) | Model loading, prediction, input checks and deployment notes |
| [Streamlit application](app.py) | Full Python prediction and analytics interface |
| `run.py` | Command-line example using the same prediction function |
| `src/` | Training, validation and prediction logic |
| [Trained model](artifacts/churn_pipeline.joblib) | Fitted preprocessing and Logistic Regression pipeline |
| [Original dataset](data/subscription-churn-sample.csv) | Fictional PageLeaf dataset |
| [Official input rules](data/input_rules.json) | Accepted input ranges and categories |
| `outputs/` | Reused analytical reports, figures and test results |
| `tests/` | Six Python prediction and reproducibility tests |
| [Deployment guide](docs/DEPLOYMENT.md) | Local and hosting instructions |
| [EdVyro Dashboard (ChurnIQ)](../EdVyro%20Dashboard/) | Responsive portfolio website, [live on Vercel](https://churniq-edvyro.vercel.app/) |
| `requirements.txt` | Required Python dependencies |

## Installation & Execution

From this project folder using Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py
streamlit run app.py
```

The Streamlit interface loads the saved pipeline. To regenerate the analyses and model, run `python -m src.train` (official Excel templates are retained separately). Only load the included model artifact from a trusted source.

## Deployment & Validation

- **Vercel portfolio website:** [ChurnIQ live dashboard](https://churniq-edvyro.vercel.app/) is deployed and the live prediction simulator was tested successfully (high-score preset: 95.6%). Source is in the sibling EdVyro Dashboard folder.
- **Official Streamlit submission:** the pack lists Streamlit Community Cloud, Hugging Face Spaces and Render; the complete Streamlit app is included. Confirm whether Vercel-only deployment is accepted by the evaluator.
- Python prediction tests and numerical browser parity have passed locally. Streamlit is not installed in the current testing runtime, so full Streamlit UI validation and approved-host deployment remain pending.

## Learning Outcomes

- Saving and loading machine learning pipelines.
- Designing validated and interpretable prediction interfaces.
- Testing edge cases and reproducing model results.
- Exporting a trained logistic model for browser-based inference.
- Structuring a repository for deployment and documenting limitations.

## Conclusion

The capstone connects trained model inference with transparent customer risk explanations and input validation. The resulting ChurnIQ dashboard integrates all four internship works in one repository, while the Streamlit implementation retains the official deployment workflow. The educational data and limitations should be considered before interpreting any score.

---

**Developed by:** Boddapati Venkata Sumanth

**Internship:** AI & Machine Learning — EdVyro

**Domain:** Machine Learning Engineering & Web Deployment

**Algorithm:** Tuned Logistic Regression
