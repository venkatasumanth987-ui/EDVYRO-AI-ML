# EdVyro Dashboard — ChurnIQ

One unified portfolio website for all four EdVyro AI & Machine Learning internship tasks. Built with HTML, CSS and JavaScript; the browser prediction engine implements the fitted selected Logistic Regression model with its exported preprocessing and coefficients.

[**Open the live ChurnIQ dashboard**](https://churniq-edvyro.vercel.app/)

## Features

- Original fictional PageLeaf dataset explorer and baseline analysis.
- Three-model comparison, grid search results and selected model metrics.
- Global and local explanations, group fairness audit and prediction simulator.
- Downloadable notebooks, official experiment/fairness spreadsheets and data.
- Responsive navigation, collapsible sidebar, light/dark theme and preset customer profiles.

## Local preview

From this folder, run `python -m http.server 8000 --directory public` and open http://localhost:8000.

## Vercel deployment

Import [EDVYRO-AI-ML](https://github.com/venkatasumanth987-ui/EDVYRO-AI-ML), choose branch main and set **Root Directory = EdVyro Dashboard**, framework preset Other, skip the build and set **Output Directory = public**. No environment variables or runtime dependencies are needed. The included vercel.json specifies the static output. The website is deployed on Vercel at [churniq-edvyro.vercel.app](https://churniq-edvyro.vercel.app/). The live dashboard and risk simulator were successfully tested.

## Official Task 05

The supplied instructions list Streamlit Community Cloud, Hugging Face Spaces or Render. The sibling [Deployed Prediction Demo Capstone](../Deployed%20Prediction%20Demo%20Capstone/) folder includes the complete Streamlit application with pipeline and validated inputs, for the specified hosting route if required. Confirm whether the Vercel-only portfolio submission is accepted.

Educational prototype using fictional PageLeaf data; not a validated production decision system.
