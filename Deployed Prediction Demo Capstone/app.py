"""Streamlit Community Cloud entrypoint. Run: streamlit run app.py"""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from src.pipeline import ROOT, FEE, predict_customer

OUT=ROOT/"outputs"; ART=ROOT/"artifacts"
st.set_page_config(page_title="ChurnIQ | PageLeaf",page_icon="📈",layout="wide")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f5f8fa;}
[data-testid="stMetric"]{background:white;border:1px solid #dce6e9;border-radius:14px;padding:18px;}
[data-testid="stMetricLabel"]{color:#48646a;}
[data-testid="stSidebar"]{background:#e6f0f0;}
.block-container{padding-top:2rem;max-width:1320px;}
.hero{background:linear-gradient(125deg,#123b44,#16686c);color:white;padding:28px 32px;border-radius:18px;margin-bottom:18px;}
.hero h1{color:white;margin:0;font-size:2.2rem}.hero p{color:#d5e9ea;margin:8px 0 0}
@media (max-width:640px){.hero{padding:20px}.hero h1{font-size:1.7rem}.block-container{padding:1rem}}
</style>""",unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    return joblib.load(ART/"churn_pipeline.joblib"),json.loads((ART/"reference.json").read_text()),json.loads((ART/"metadata.json").read_text())
@st.cache_data
def read_csv(name): return pd.read_csv(OUT/name)
@st.cache_data
def read_json(name): return json.loads((OUT/name).read_text())
try:
    model,ref,meta=load_bundle()
except (FileNotFoundError,ValueError,ImportError) as e:
    st.error("Model artifacts unavailable. From the project root run: python -m src.train");st.stop()

stats=read_json("dataset_summary.json")
st.markdown('<div class="hero"><h1>ChurnIQ</h1><p>PageLeaf · Customer retention intelligence</p></div>',unsafe_allow_html=True)
st.caption("EdVyro AI & ML internship | Fictional practice dataset · Educational prototype")
a,b,c,d=st.columns(4)
a.metric("Customers",f'{stats["customers"]:,}')
b.metric("Observed churn",f'{stats["churn_rate"]:.1%}')
c.metric("Test F1",f'{meta["metrics"]["f1"]:.3f}')
d.metric("Test ROC-AUC",f'{meta["metrics"]["roc_auc"]:.3f}')
predict,overview,models,explain,fair=st.tabs(["Predict risk","Data exploration","Models","Explainability","Fairness"])

with predict:
    st.subheader("Customer risk assessment")
    st.write("Enter customer details to estimate their probability of churn with the trained pipeline.")
    with st.form("customer_form"):
        x,y,z=st.columns(3)
        with x:
            region=st.selectbox("Region",["North","South","East","West"])
            plan=st.selectbox("Subscription plan",list(FEE))
            tenure=st.number_input("Tenure (months)",1,48,12)
            books=st.number_input("Books read (last 30 days)",0,10,3)
        with y:
            session=st.number_input("Average session (minutes)",1.,43.7,18.5,step=.1)
            missing_session=st.checkbox("Session duration unavailable")
            tickets=st.number_input("Support tickets (90 days)",0,4,1)
            rating=st.number_input("App rating",1.,5.,3.,step=.5)
            missing_rating=st.checkbox("App rating unavailable")
        with z:
            autopay=st.radio("Autopay",["yes","no"],horizontal=True)
            discount=st.radio("Discount used",["yes","no"],horizontal=True)
            login=st.number_input("Days since last login",0,51,6)
        submitted=st.form_submit_button("Calculate churn risk",type="primary",use_container_width=True)
    if submitted:
        values=dict(region=region,plan=plan,monthly_fee_inr=FEE[plan],tenure_months=tenure,books_read_last_30d=books,avg_session_min=None if missing_session else session,support_tickets_90d=tickets,app_rating=None if missing_rating else rating,days_since_last_login=login,autopay=autopay,discount_used=discount)
        try:st.session_state["last_prediction"]=(predict_customer(model,values,ref),values)
        except ValueError as e:st.error(str(e));st.session_state.pop("last_prediction",None)
    if "last_prediction" in st.session_state:
        result,values=st.session_state["last_prediction"]
        p=result["probability"]; st.divider()
        left,right=st.columns([1,2])
        with left:
            st.metric("Estimated churn risk",f"{p:.1%}")
            st.caption(f"Risk band: {result['risk_band']} (illustrative)")
            st.progress(p)
            if result["prediction"]:st.warning("Likely churn at the 0.50 decision threshold.")
            else:st.success("Likely stay at the 0.50 decision threshold.")
            st.caption(f"Model: {meta['model']} · Fee: INR {values['monthly_fee_inr']}")
        with right:
            st.markdown("#### Top three model reasons")
            for r in result["reasons"]:
                delta=r["delta"]*100;direction="raises" if delta>0 else "lowers" if delta<0 else "does not change"
                st.markdown(f"**{r['label']}** · {r['actual'] if r['actual'] is not None else 'Missing'}")
                st.caption(f"{direction.capitalize()} score by {abs(delta):.1f} percentage points versus reference {r['reference']}.")
            st.caption("One feature replaced at a time with a training median/mode. Differences are not causal and do not add up.")
        st.download_button("Save prediction report",json.dumps({"input":values,**result},indent=2,default=str),file_name="churn_prediction.json",mime="application/json")
    st.info("Scores are model estimates on fictional training data, not calibrated guarantees or automated decisions. Inputs outside the training ranges may be unreliable.")

with overview:
    st.subheader("Data quality & customer behavior")
    st.write(f"Train: {stats['train_size']} / Test: {stats['test_size']} · Stratified 80:20 split, seed 42. Customer ID excluded.")
    st.dataframe(read_csv("missing_values.csv"),hide_index=True,use_container_width=True)
    for idx in range(0,4,2):
        cols=st.columns(2)
        for col,img in zip(cols,["01_login_days.png","02_tenure.png","03_reading.png","04_churn_by_plan.png"][idx:idx+2]):
            col.image(str(OUT/"figures"/img),use_container_width=True)
with models:
    st.subheader("Model comparison")
    st.write("Selected solely by mean 5-fold training cross-validation F1; the 20% holdout is reported separately.")
    st.dataframe(read_csv("baseline_metrics.csv").round(3),hide_index=True,use_container_width=True)
    st.image(str(OUT/"figures/05_baseline_confusion.png"),use_container_width=True)
    st.dataframe(read_csv("model_comparison.csv").round(3),hide_index=True,use_container_width=True)
    st.dataframe(read_csv("selected_test_metrics.csv").round(3),hide_index=True,use_container_width=True)
    st.download_button("Download official experiment log", (OUT/"experiment_log_completed.xlsx").read_bytes(), "experiment_log_completed.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.success(f"Selected model: {meta['model']}")
    st.image(str(OUT/"figures/06_model_comparison.png"),use_container_width=True)
    st.image(str(OUT/"figures/07_roc_curves.png"),use_container_width=True)
    st.download_button("Download all grid search settings",(OUT/"grid_search_results.csv").read_bytes(),"grid_search_results.csv","text/csv")
with explain:
    st.subheader("Model interpretability")
    st.image(str(OUT/"figures/09_feature_importance.png"),use_container_width=True)
    st.dataframe(read_csv("feature_importance.csv").head(5).round(4),hide_index=True,use_container_width=True)
    st.image(str(OUT/"figures/10_local_explanations.png"),use_container_width=True)
    for e in read_json("customer_explanations.json"):
        with st.expander(f"{e['customer_id']} · {e['case']} · {e['risk']:.1%}"):
            st.write(f"Actual churn: {e['actual_churn']} · Prediction: {e['prediction']}")
            st.dataframe(pd.DataFrame(e["effects"][:3]).round(4),hide_index=True,use_container_width=True)
            st.write("Suggested action: "+e["action"])
    st.dataframe(read_csv("feature_behavior_context.csv").round(3),hide_index=True,use_container_width=True)
    st.caption("Permutation importance uses a repeated ROC-AUC drop on the holdout set. It measures model reliance, not causal impact; correlated inputs may share influence.")
with fair:
    st.subheader("Group error analysis")
    st.image(str(OUT/"figures/11_fairness.png"),use_container_width=True)
    st.dataframe(read_csv("fairness_by_group.csv").round(3),hide_index=True,use_container_width=True)
    st.download_button("Download official fairness check", (OUT/"fairness_check_completed.xlsx").read_bytes(), "fairness_check_completed.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.write("Recall = detected churners / actual churners. False-positive rate = wrongly flagged stayers / actual stayers. Small group counts make estimates uncertain.")
    st.info("Next step: assess errors on a larger validation set and test an alternative model without region, then compare performance and group gaps before any real use.")
