"""Reusable preprocessing, model comparison, explanation and prediction logic."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/subscription-churn-sample.csv"
SEED = 42
NUM = ["monthly_fee_inr","tenure_months","books_read_last_30d","avg_session_min","support_tickets_90d","app_rating","days_since_last_login"]
CAT = ["region","plan","autopay","discount_used"]
FEATURES = NUM + CAT
TARGET = "churned"
FEE = {"Basic":149,"Standard":249,"Premium":399}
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

