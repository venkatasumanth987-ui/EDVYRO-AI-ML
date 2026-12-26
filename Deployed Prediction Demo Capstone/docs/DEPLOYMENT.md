# Deployment Instructions

## Vercel portfolio dashboard

Import the public GitHub repository EDVYRO-AI-ML in Vercel and choose main. Set Root Directory to EdVyro Dashboard, Other framework preset, blank build/install commands, Output Directory public. The [production dashboard](https://churniq-edvyro.vercel.app/) is deployed. The overview and risk simulator were verified live, including the 95.6% high-score preset. The verified URL is recorded in the root README. For further releases, check all navigation sections, downloads and predictions.

## Streamlit official-submission route

From Deployed Prediction Demo Capstone, install Python 3.12 dependencies with `python -m pip install -r requirements.txt`; run tests using `python -m unittest discover -s tests -v`, and launch with `streamlit run app.py`. For Streamlit Community Cloud, import the same repository and branch main, and enter `Deployed Prediction Demo Capstone/app.py` as its main file path. The requirements.txt and all supporting files are included in this folder. The original pack also lists Hugging Face Spaces and Render.

Try valid input, missing rating or duration, negative/oversized values, top reasons and report download. Do not mark official deployment complete until the required public URL is verified.
