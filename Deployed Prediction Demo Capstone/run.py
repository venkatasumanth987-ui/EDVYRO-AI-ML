"""Launch the complete interactive Streamlit prototype: streamlit run app.py."""
from src.pipeline import ROOT,predict_customer
import json,joblib

if __name__ == "__main__":
    model=joblib.load(ROOT/"artifacts/churn_pipeline.joblib")
    ref=json.loads((ROOT/"artifacts/reference.json").read_text())
    sample={"region":"North","plan":"Standard","monthly_fee_inr":249,"tenure_months":12,"books_read_last_30d":3,"avg_session_min":18.5,"support_tickets_90d":1,"autopay":"yes","discount_used":"no","app_rating":3.0,"days_since_last_login":6}
    print(json.dumps(predict_customer(model,sample,ref),indent=2,default=str))
