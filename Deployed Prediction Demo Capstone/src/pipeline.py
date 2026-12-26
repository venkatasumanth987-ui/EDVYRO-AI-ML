"""Reusable preprocessing, model comparison, explanation and prediction logic."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/subscription-churn-sample.csv"
SEED = 42
NUM = ["monthly_fee_inr","tenure_months","books_read_last_30d","avg_session_min","support_tickets_90d","app_rating","days_since_last_login"]
CAT = ["region","plan","autopay","discount_used"]
FEATURES = NUM + CAT
TARGET = "churned"
FEE = {"Basic":149,"Standard":249,"Premium":399}
INPUT_RULES = json.loads((ROOT / "data/input_rules.json").read_text())
INPUT_RANGES = INPUT_RULES["numeric_ranges_seen_in_data"]
ALLOWED = INPUT_RULES["allowed_values"]
LABELS = {"monthly_fee_inr":"Monthly fee","tenure_months":"Subscription tenure","books_read_last_30d":"Books read (30 days)","avg_session_min":"Average session duration","support_tickets_90d":"Support tickets (90 days)","app_rating":"App rating","days_since_last_login":"Days since last login","region":"Region","plan":"Subscription plan","autopay":"Autopay","discount_used":"Discount used"}
def load_data():
    df = pd.read_csv(DATA)
    assert df.customer_id.is_unique and set(df[TARGET].unique()) == {0,1}
    return df

def split(df):
    return train_test_split(df[FEATURES], df[TARGET], test_size=.20, stratify=df[TARGET], random_state=SEED)

def preprocessor():
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), CAT)
    ])

def make_pipeline(model):
    return Pipeline([("preprocess", preprocessor()), ("model", model)])

def score(model, X, y):
    pred = model.predict(X); p = model.predict_proba(X)[:,1]
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0), recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0), roc_auc=roc_auc_score(y,p), tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def fit_baseline(X,y):
    return (make_pipeline(DummyClassifier(strategy="constant",constant=0)).fit(X,y),
            make_pipeline(LogisticRegression(max_iter=2000,random_state=SEED)).fit(X,y))

def tune(X,y):
    """Choose by training CV F1; never use test metrics to select a model."""
    specs = {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=SEED), {"model__C":[.1,1,10],"model__class_weight":[None,"balanced"]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"model__max_depth":[3,5,8],"model__min_samples_leaf":[5,15],"model__class_weight":[None,"balanced"]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED,n_jobs=1), {"model__n_estimators":[100,200],"model__max_depth":[4,8,None],"model__min_samples_leaf":[3,10],"model__class_weight":[None,"balanced"]})
    }
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    scoring={"precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc","accuracy":"accuracy"}
    searches = {}
    for name,(model,grid) in specs.items():
        search=GridSearchCV(make_pipeline(model),grid,scoring=scoring,refit="f1",cv=cv,n_jobs=2,return_train_score=False,error_score="raise")
        search.fit(X,y); searches[name] = search
    winner=max(searches,key=lambda n: searches[n].best_score_)
    return searches,winner

def reference(X):
    return {c:float(X[c].median()) for c in NUM} | {c:str(X[c].mode().iloc[0]) for c in CAT}

def explanations(model, row, ref):
    """One-at-a-time reference replacement. Effects are not additive or causal."""
    row=row[FEATURES].copy()
    p=float(model.predict_proba(row)[0,1])
    records=[]
    for feature in FEATURES:
        alt=row.copy()
        alt[feature]=ref[feature]
        altp=float(model.predict_proba(alt)[0,1])
        actual=row.iloc[0][feature]
        records.append(dict(feature=feature,label=LABELS[feature],actual=None if pd.isna(actual) else actual,reference=ref[feature],delta=p-altp))
    return sorted(records,key=lambda r:abs(r["delta"]),reverse=True)

def fairness(X,y,pred):
    rows=[]
    for attr in ["region","plan"]:
        for group in sorted(X[attr].unique()):
            mask=(X[attr]==group).to_numpy()
            tn,fp,fn,tp=confusion_matrix(y.to_numpy()[mask],np.asarray(pred)[mask],labels=[0,1]).ravel()
            rows.append(dict(group_type=attr,group=group,n=int(mask.sum()),positives=int(tp+fn),negatives=int(tn+fp),tp=int(tp),fn=int(fn),fp=int(fp),tn=int(tn),
                recall=float(tp/(tp+fn)) if tp+fn else np.nan,false_positive_rate=float(fp/(fp+tn)) if fp+tn else np.nan))
    return pd.DataFrame(rows)

def validate_customer(values):
    """Reject invalid categories, inconsistent fee and out-of-range numeric values."""
    vals=dict(values)
    categories={k:set(v) for k,v in ALLOWED.items()}
    for k,valid in categories.items():
        if vals.get(k) not in valid: raise ValueError(f"Invalid {k}: choose from {sorted(valid)}.")
    if vals.get("monthly_fee_inr") != FEE[vals["plan"]]: raise ValueError("Monthly fee must match the selected plan.")
    ranges={k:v for k,v in INPUT_RANGES.items() if k!="monthly_fee_inr"}
    ints={"tenure_months","books_read_last_30d","support_tickets_90d","days_since_last_login"}
    for k,(lo,hi) in ranges.items():
        v=vals.get(k)
        if k in {"avg_session_min","app_rating"} and (v is None or pd.isna(v)):
            vals[k]=np.nan; continue
        if isinstance(v,bool) or not isinstance(v,(int,float,np.integer,np.floating)) or not np.isfinite(v) or not lo<=v<=hi or (k in ints and int(v)!=v):
            raise ValueError(f"{LABELS[k]} must be between {lo} and {hi}"+(" (whole number)." if k in ints else "."))
    return pd.DataFrame([vals],columns=FEATURES)

def predict_customer(model, values, ref):
    row=validate_customer(values)
    p=float(model.predict_proba(row)[0,1])
    band="Low" if p<.33 else "Moderate" if p<.65 else "High"
    return {"probability":p,"risk_band":band,"prediction":int(model.predict(row)[0]),"reasons":explanations(model,row,ref)[:3]}
