"""Audit the previously selected model; write reproducible global and local explanations and fairness outputs."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .pipeline import *

OUT=ROOT/"outputs"; FIG=OUT/"figures"; ART=ROOT/"artifacts"
for p in [OUT,FIG,ART]: p.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({"figure.dpi":140,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","font.size":10,"axes.labelcolor":"#334155","xtick.color":"#475569","ytick.color":"#475569","figure.facecolor":"white"})
COLORS=["#267D82","#E06D54"]
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG/name,bbox_inches="tight"); plt.close()
def dump(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))
def fmt(x): return f"{x:.3f}"
def main():
    df=load_data()
    Xtr,Xte,ytr,yte=split(df)
    model=joblib.load(ART/"churn_pipeline.joblib")
    ref=json.loads((ART/"reference.json").read_text())
    importance=permutation_importance(model,Xte,yte,scoring="roc_auc",n_repeats=20,random_state=SEED,n_jobs=2)
    imp=pd.DataFrame({"feature":FEATURES,"label":[LABELS[f] for f in FEATURES],"mean_auc_drop":importance.importances_mean,"std_auc_drop":importance.importances_std}).sort_values("mean_auc_drop",ascending=False)
    imp.to_csv(OUT/"feature_importance.csv",index=False)
    print("IMPORTANCE\n",imp.head(5).to_string(index=False),flush=True)
    q=imp.sort_values("mean_auc_drop");fig,ax=plt.subplots(figsize=(8,5));ax.barh(q.label,q.mean_auc_drop,xerr=q.std_auc_drop,color="#267D82",alpha=.9);ax.axvline(0,color="#64748b",lw=1);ax.set(xlabel="Mean ROC-AUC decrease (20 permutations; ± SD)",title="Global permutation importance (holdout)");savefig("09_feature_importance.png")
    probs=model.predict_proba(Xte)[:,1];pred=model.predict(Xte)
    order=np.argsort(probs); example_ids=[order[0],int(np.argmin(np.abs(probs-.5))),order[-1]]
    local=[]
    for pos,label,action in zip(example_ids,["Low score","Borderline score","High score"],["Continue normal service; offer reading recommendations without unnecessary outreach.","Offer a short, voluntary check-in to understand satisfaction or engagement before deciding on outreach.","Prioritize a human-reviewed support check-in; ask about reading barriers and service issues."]):
        row=Xte.iloc[[pos]]; effects=explanations(model,row,ref)
        record={"case":label,"customer_id":str(df.loc[row.index[0],"customer_id"]),"actual_churn":int(yte.iloc[pos]),"risk":float(probs[pos]),"prediction":int(pred[pos]),"action":action,"features":{k:(None if pd.isna(v) else v) for k,v in row.iloc[0].items()},"effects":effects}
        local.append(record)
    dump(OUT/"customer_explanations.json",local)
    contexts=[]
    for feature,left_label,left,right_label,right in [("app_rating","Rating 1–3",df.app_rating<=3,"Rating 4–5",df.app_rating>=4),("books_read_last_30d","0–2 books",df.books_read_last_30d<=2,"3+ books",df.books_read_last_30d>=3),("autopay","Autopay no",df.autopay=="no","Autopay yes",df.autopay=="yes"),("tenure_months","1–6 months",df.tenure_months<=6,"7+ months",df.tenure_months>6),("days_since_last_login","10+ days",df.days_since_last_login>=10,"0–9 days",df.days_since_last_login<10)]:
        contexts.append(dict(feature=feature,group_a=left_label,n_a=int(left.sum()),churn_rate_a=df.loc[left,"churned"].mean(),group_b=right_label,n_b=int(right.sum()),churn_rate_b=df.loc[right,"churned"].mean()))
    pd.DataFrame(contexts).to_csv(OUT/"feature_behavior_context.csv",index=False)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for ax,ex in zip(axs,local):
        reasons=ex["effects"][:3][::-1]; vals=[r["delta"]*100 for r in reasons]
        ax.barh([r["label"] for r in reasons],vals,color=[COLORS[1] if v>0 else COLORS[0] for v in vals]);ax.axvline(0,color="#64748b",lw=1);ax.set_title(f'{ex["customer_id"]}: {ex["risk"]:.1%} risk');ax.set_xlabel("Score difference (pp)")
    savefig("10_local_explanations.png")
    fair=fairness(Xte,yte,pred);fair.to_csv(OUT/"fairness_by_group.csv",index=False)
    print("FAIRNESS\n",fair.to_string(index=False),flush=True)
    fig,ax=plt.subplots(figsize=(9,4));g=np.arange(len(fair));ax.bar(g-.18,fair.recall,.36,label="Recall",color=COLORS[0]);ax.bar(g+.18,fair.false_positive_rate,.36,label="False-positive rate",color=COLORS[1]);ax.set(xticks=g,xticklabels=[f"{r.group}\n(n={r.n})" for r in fair.itertuples()],ylim=(0,1.05),ylabel="Rate",title="Error rates across regions and subscription plans");ax.legend();savefig("11_fairness.png")
    pd.DataFrame({"customer_id":df.loc[Xte.index,"customer_id"],"actual":yte,"predicted":pred,"risk":probs,"region":Xte.region,"plan":Xte.plan}).to_csv(OUT/"test_predictions.csv",index=False)
    print("All artifacts created.",flush=True)
if __name__=="__main__":main()
